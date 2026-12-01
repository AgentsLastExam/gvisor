// Copyright 2022 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package cgroup

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	systemdDbus "github.com/coreos/go-systemd/v22/dbus"
	dbus "github.com/godbus/dbus/v5"
	specs "github.com/opencontainers/runtime-spec/specs-go"
	"golang.org/x/sys/unix"
	"gvisor.dev/gvisor/pkg/cleanup"
	"gvisor.dev/gvisor/pkg/log"
)

// compatDirControllers are the v2 controllers populated on the compat cgroup
// directory created by installCompatDir for cAdvisor's container_spec_*
// series. Limited to controllers whose interface files cAdvisor reads as
// spec values (memory.max, cpu.max / cpu.weight, pids.max). Other controllers
// (cpuset, io, hugetlb) are intentionally excluded: they don't surface as
// container_spec_* and writing them widens the failure surface on hosts where
// they aren't enabled in the parent slice's cgroup.subtree_control.
var compatDirControllers = []string{"cpu", "memory", "pids"}

var (
	// ErrBadResourceSpec indicates that a cgroupSystemd function was
	// passed a specs.LinuxResources object that is impossible or illegal
	// to process.
	ErrBadResourceSpec = errors.New("misconfigured resource spec")
	// ErrInvalidSlice indicates that the slice name passed via cgroup.Path is
	// invalid.
	ErrInvalidSlice = errors.New("invalid slice name")
)

// cgroupSystemd represents a cgroupv2 managed by systemd.
type cgroupSystemd struct {
	cgroupV2
	// Name is the name of the of the systemd scope that controls the cgroups.
	Name string
	// Parent is the encapsulating slice.
	Parent string
	// ScopePrefix is the prefix for the scope name.
	ScopePrefix string
	// ManagerRoot is the cgroup of the systemd manager that owns the scope,
	// relative to the unified mountpoint. It is empty for the system manager
	// and names the user's manager (e.g.
	// /user.slice/user-1000.slice/user@1000.service) when runsc runs as root
	// of a user namespace that an unprivileged user owns, as under rootless
	// Docker.
	ManagerRoot string

	// initialResources is retained from Install until a successful Join.
	// It is not serialized; Update receives the current resources explicitly.
	initialResources *specs.LinuxResources

	properties []systemdDbus.Property
	dbusConn   *systemdDbus.Conn
}

func newCgroupV2Systemd(cgv2 *cgroupV2) (*cgroupSystemd, error) {
	if !isRunningSystemd() {
		return nil, fmt.Errorf("systemd not running on host")
	}
	ctx := context.Background()
	cg := &cgroupSystemd{cgroupV2: *cgv2}
	// Parse the path from expected "slice:prefix:name"
	// for e.g. "system.slice:docker:1234"
	parts := strings.Split(cg.Path, ":")
	if len(parts) != 3 {
		return nil, fmt.Errorf("expected cgroupsPath to be of format \"slice:prefix:name\" for systemd cgroups, got %q instead", cg.Path)
	}
	cg.Parent = parts[0]
	cg.ScopePrefix = parts[1]
	cg.Name = parts[2]
	if err := validSlice(cg.Parent); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidGroupPath, err)
	}
	conn, err := systemdConn(ctx)
	if err != nil {
		return nil, err
	}
	if _, rootless := hostUIDOfRoot(); rootless {
		root, err := managerControlGroup(conn)
		if err != nil {
			conn.Close()
			return nil, err
		}
		cg.ManagerRoot = root
	}
	// Rewrite Path so that it is compatible with cgroupv2 methods.
	cg.Path = filepath.Join(cg.ManagerRoot, expandSlice(cg.Parent), cg.unitName())
	version, err := systemdVersion(conn)
	if err != nil {
		return nil, fmt.Errorf("reading systemd version: %w", err)
	}
	if version < 244 {
		return nil, fmt.Errorf("systemd version %d not supported, please upgrade to at least 244", version)
	}
	cg.dbusConn = conn
	return cg, err
}

// installCompatDir creates the compat cgroup directory under the parent slice
// (tracked in c.Own so cgroupV2.Uninstall removes it at container destroy)
// and, when res is non-nil, best-effort populates the spec-limit files
// cAdvisor reads as container_spec_*. Used in place of Install for systemd v2,
// where Install only stages dbus properties and the directory is otherwise
// created by Join() via StartTransientUnit -- inappropriate for a
// process-less compat cgroup.
func (c *cgroupSystemd) installCompatDir(res *specs.LinuxResources) error {
	path := c.MakePath("")
	if err := os.MkdirAll(path, 0o755); err != nil {
		return fmt.Errorf("creating compat cgroup dir %q: %w", path, err)
	}
	alreadyTracked := false
	for _, owned := range c.Own {
		if owned == path {
			alreadyTracked = true
			break
		}
	}
	if !alreadyTracked {
		c.Own = append(c.Own, path)
	}

	// Best-effort spec-file population. Controllers that aren't enabled in
	// the parent slice's cgroup.subtree_control don't have leaf interface
	// files; setValue then returns ENOENT, which we swallow. The compat dir
	// must always succeed at directory level (#6657 precedent: the compat
	// path must never block container start).
	if res == nil {
		return nil
	}
	for _, name := range compatDirControllers {
		ctrlr, ok := controllers2[name]
		if !ok {
			continue
		}
		if err := ctrlr.set(res, path); err != nil {
			if isCompatDirIgnorableErr(err) {
				log.Debugf("Skipping %q spec-file population for compat cgroup %q: %v", name, path, err)
				continue
			}
			return fmt.Errorf("populating %q spec files for compat cgroup %q: %w", name, path, err)
		}
	}
	return nil
}

// isCompatDirIgnorableErr reports whether err from a best-effort spec-file
// write is safe to swallow: the interface file may not exist (controller not
// in subtree_control), the mount may be read-only, or we may lack permission.
// None of these should block container start.
func isCompatDirIgnorableErr(err error) bool {
	return errors.Is(err, os.ErrNotExist) ||
		errors.Is(err, os.ErrPermission) ||
		errors.Is(err, unix.EROFS)
}

// Install configures the properties for a scope unit but does not start the
// unit.
func (c *cgroupSystemd) Install(res *specs.LinuxResources) error {
	log.Debugf("Installing systemd cgroup resource controller under %v", c.Parent)
	c.properties = append(c.properties, systemdDbus.PropSlice(c.Parent))
	c.properties = append(c.properties, systemdDbus.PropDescription("Secure container "+c.Name))
	pid := os.Getpid()
	c.properties = append(c.properties, systemdDbus.PropPids(uint32(pid)))
	// We always want proper accounting for the container for reporting resource
	// usage.
	c.addProp("MemoryAccounting", true)
	c.addProp("CPUAccounting", true)
	c.addProp("TasksAccounting", true)
	c.addProp("IOAccounting", true)
	// Delegate must be true so that the container can manage its own cgroups.
	c.addProp("Delegate", true)
	// For compatibility with runc.
	c.addProp("DefaultDependencies", false)

	props, err := c.resourceProps(res)
	if err != nil {
		return err
	}
	c.properties = append(c.properties, props...)
	c.initialResources = res
	return nil
}

// Update updates the cgroup resources of an existing systemd unit.
func (c *cgroupSystemd) Update(res *specs.LinuxResources) error {
	log.Debugf("Updating systemd cgroup resource controller under %v", c.Parent)
	props, err := c.resourceProps(res)
	if err != nil {
		return err
	}

	ctx := context.Background()
	conn, err := systemdConn(ctx)
	if err != nil {
		return err
	}
	c.dbusConn = conn
	// Our systemd units are transient, hence runtime=true.
	if err := c.dbusConn.SetUnitPropertiesContext(ctx, c.unitName(), true /* runtime */, props...); err != nil {
		return fmt.Errorf("error setting systemd unit properties: %v", err)
	}
	return (&io2{}).set(res, c.MakePath(""))
}

func (c *cgroupSystemd) unitName() string {
	return fmt.Sprintf("%s-%s.scope", c.ScopePrefix, c.Name)
}

// MakePath builds a path to the given controller.
func (c *cgroupSystemd) MakePath(string) string {
	fullSlicePath := expandSlice(c.Parent)
	path := filepath.Join(c.Mountpoint, c.ManagerRoot, fullSlicePath, c.unitName())
	return path
}

// CloneIntoCgroup implements Cgroup.CloneIntoCgroup.
func (c *cgroupSystemd) CloneIntoCgroup() (*os.File, error) {
	// Can't use CLONE_INTO_CGROUP here because systemd is the thing doing the
	// process migration, not us.
	return nil, fmt.Errorf("CLONE_INTO_CGROUP cannot be used with systemd cgroup %q", c.unitName())
}

// Join implements Cgroup.Join.
func (c *cgroupSystemd) Join() (func(), error) {
	log.Debugf("Joining systemd cgroup %v", c.unitName())
	timeout := 30 * time.Second
	ctx := context.Background()
	// Clean up partially created cgroups on error. Errors during cleanup itself
	// are ignored.
	clean := cleanup.Make(func() { _ = c.Uninstall() })
	defer clean.Clean()

	conn, err := systemdConn(ctx)
	if err != nil {
		return nil, err
	}
	c.dbusConn = conn
	unitName := c.unitName()
	statusChan := make(chan string)
	timedCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	if _, err := c.dbusConn.StartTransientUnitContext(timedCtx, unitName, "replace", c.properties, statusChan); err == nil {
		s := <-statusChan
		close(statusChan)
		switch s {
		case "done":
		// All cases that are not "done" according to the dbus package.
		case "cancelled", "timeout", "failed", "dependency", "skipped":
			c.dbusConn.ResetFailedUnitContext(ctx, unitName)
			return nil, fmt.Errorf("error creating systemd unit `%s`: got %s", unitName, s)
		default:
			c.dbusConn.ResetFailedUnitContext(ctx, unitName)
			return nil, fmt.Errorf("unknown job completion status %q", s)
		}
	} else if unitAlreadyExists(err) {
		if err := c.dbusConn.AttachProcessesToUnit(timedCtx, unitName, "" /* subcgroup */, []uint32{uint32(os.Getpid())}); err != nil {
			return nil, fmt.Errorf("error joining systemd unit `%s`: %w", unitName, err)
		}
		c.initialResources = nil
		return clean.Release(), nil
	} else {
		return nil, fmt.Errorf("systemd error: %v", err)
	}
	if _, err = c.createCgroupPaths(); err != nil {
		return nil, err
	}
	if err := (&io2{}).set(c.initialResources, c.MakePath("")); err != nil {
		return nil, err
	}
	c.initialResources = nil
	return clean.Release(), nil
}

// unitAlreadyExists returns true if the error is that a systemd unit already
// exists.
func unitAlreadyExists(err error) bool {
	if err != nil {
		var derr dbus.Error
		if errors.As(err, &derr) {
			return strings.Contains(derr.Name, "org.freedesktop.systemd1.UnitExists")
		}
	}
	return false
}

// systemd represents slice hierarchy using `-`, so we need to follow suit when
// generating the path of slice. Essentially, test-a-b.slice becomes
// /test.slice/test-a.slice/test-a-b.slice.
func expandSlice(slice string) string {
	var path, prefix string
	suffix := ".slice"
	sliceName := strings.TrimSuffix(slice, suffix)
	// If input was -.slice, we should just return root now.
	if sliceName == "-" {
		return "/"
	}
	for _, component := range strings.Split(sliceName, "-") {
		// Append the component to the path and to the prefix.
		path += "/" + prefix + component + suffix
		prefix += component + "-"
	}
	return path
}

func validSlice(slice string) error {
	suffix := ".slice"
	// Name has to end with ".slice", but can't be just ".slice".
	if slice == suffix || !strings.HasSuffix(slice, suffix) {
		return fmt.Errorf("%w: %s", ErrInvalidSlice, slice)
	}

	// Path-separators are not allowed.
	if strings.Contains(slice, "/") {
		return fmt.Errorf("%w: %s", ErrInvalidSlice, slice)
	}

	sliceName := strings.TrimSuffix(slice, suffix)
	// If input was -.slice, we should just return root now.
	if sliceName == "-" {
		return nil
	}
	for _, component := range strings.Split(sliceName, "-") {
		// test--a.slice isn't permitted, nor is -test.slice.
		if component == "" {
			return fmt.Errorf("%w: %s", ErrInvalidSlice, slice)
		}
	}
	return nil
}

var systemdCheck struct {
	once  sync.Once
	cache bool
}

func isRunningSystemd() bool {
	systemdCheck.once.Do(func() {
		fi, err := os.Lstat("/run/systemd/system")
		systemdCheck.cache = err == nil && fi.IsDir()
	})
	return systemdCheck.cache
}

func systemdVersion(conn *systemdDbus.Conn) (int, error) {
	vStr, err := conn.GetManagerProperty("Version")
	if err != nil {
		return -1, err
	}
	// vStr should be of the form:
	// "v245.4-1.fc32", "245", "v245-1.fc32", "245-1.fc32" (without quotes).
	// The result for all of the above should be 245.
	// Thus, we unconditionally remove the "v" prefix
	// and then match on the first integer we can grab.
	re := regexp.MustCompile(`v?([0-9]+)`)
	matches := re.FindStringSubmatch(vStr)
	if len(matches) < 2 {
		return -1, fmt.Errorf("can't parse version %q: incorrect number of matches %d", vStr, len(matches))
	}
	version, err := strconv.Atoi(matches[1])
	if err != nil {
		return -1, fmt.Errorf("%w: can't parse version %q", err, vStr)
	}
	return version, nil
}

func (c *cgroupSystemd) addProp(name string, value any) {
	if value == nil {
		return
	}
	c.properties = append(c.properties, newProp(name, value))
}

func newProp(name string, units any) systemdDbus.Property {
	return systemdDbus.Property{
		Name:  name,
		Value: dbus.MakeVariant(units),
	}
}

// resourceProps returns the unit properties that apply `res`.
func (c *cgroupSystemd) resourceProps(res *specs.LinuxResources) ([]systemdDbus.Property, error) {
	var resProps []systemdDbus.Property
	for controllerName, ctrlr := range controllers2 {
		// First check if our controller is found in the system.
		found := false
		for _, knownController := range c.Controllers {
			if controllerName == knownController {
				found = true
				break
			}
		}
		if found {
			props, err := ctrlr.generateProperties(res)
			if err != nil {
				return nil, err
			}
			resProps = append(resProps, props...)
			continue
		}
		if ctrlr.optional() {
			if err := ctrlr.skip(res); err != nil {
				return nil, err
			}
		} else {
			return nil, fmt.Errorf("mandatory cgroup controller %q is missing for %q", controllerName, c.Path)
		}
	}
	return resProps, nil
}

// CreateMockSystemdCgroup returns a mock Cgroup configured for systemd. This
// is useful for testing.
func CreateMockSystemdCgroup() Cgroup {
	return &cgroupSystemd{
		Name:        "test",
		ScopePrefix: "runsc",
		Parent:      "system.slice",
		cgroupV2: cgroupV2{
			Mountpoint: "/sys/fs/cgroup",
			Path:       "/a/random/path",
		},
	}
}

// systemdConn connects to the systemd manager that owns the container's
// cgroups. That is the system manager, unless runsc runs as root of a user
// namespace whose root is an unprivileged user on the host, as under rootless
// Docker: the system manager then refuses to create the scope
// ("Interactive authentication required"), so runsc uses that user's own
// manager over the session bus, as runc does. The bus authenticates the peer
// by its host uid, so the connection names that uid rather than the
// namespace's 0.
func systemdConn(ctx context.Context) (*systemdDbus.Conn, error) {
	uid, rootless := hostUIDOfRoot()
	if !rootless {
		return systemdDbus.NewWithContext(ctx)
	}
	address, err := userBusAddress(uid)
	if err != nil {
		return nil, err
	}
	return systemdDbus.NewConnection(func() (*dbus.Conn, error) {
		conn, err := dbus.Dial(address, dbus.WithContext(ctx))
		if err != nil {
			return nil, fmt.Errorf("dialing the user's session bus %q: %w", address, err)
		}
		if err := conn.Auth([]dbus.Auth{dbus.AuthExternal(strconv.Itoa(uid))}); err != nil {
			conn.Close()
			return nil, fmt.Errorf("authenticating to the user's session bus as uid %d: %w", uid, err)
		}
		if err := conn.Hello(); err != nil {
			conn.Close()
			return nil, err
		}
		return conn, nil
	})
}

// hostUIDOfRoot returns the uid that the calling process's effective uid maps
// to in the parent user namespace, and whether that is an unprivileged user,
// i.e. whether runsc runs rootless under a user namespace.
func hostUIDOfRoot() (int, bool) {
	data, err := os.ReadFile("/proc/self/uid_map")
	if err != nil {
		return 0, false
	}
	euid := uint64(os.Geteuid())
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		fields := strings.Fields(line)
		if len(fields) != 3 {
			continue
		}
		inside, err1 := strconv.ParseUint(fields[0], 10, 32)
		outside, err2 := strconv.ParseUint(fields[1], 10, 32)
		length, err3 := strconv.ParseUint(fields[2], 10, 32)
		if err1 != nil || err2 != nil || err3 != nil {
			continue
		}
		if euid >= inside && euid < inside+length {
			host := outside + (euid - inside)
			return int(host), host != 0
		}
	}
	return 0, false
}

// userBusAddress returns the address of the session bus of the user with
// the given host uid.
func userBusAddress(uid int) (string, error) {
	if address := os.Getenv("DBUS_SESSION_BUS_ADDRESS"); address != "" {
		return address, nil
	}
	candidates := []string{fmt.Sprintf("/run/user/%d/bus", uid)}
	if dir := os.Getenv("XDG_RUNTIME_DIR"); dir != "" {
		candidates = append([]string{filepath.Join(dir, "bus")}, candidates...)
	}
	for _, path := range candidates {
		if fi, err := os.Stat(path); err == nil && fi.Mode()&os.ModeSocket != 0 {
			return "unix:path=" + path, nil
		}
	}
	return "", fmt.Errorf("rootless systemd cgroups need the session bus of uid %d: none of %v is a socket; set DBUS_SESSION_BUS_ADDRESS", uid, candidates)
}

// managerControlGroup returns the cgroup of the manager conn talks to,
// relative to the unified mountpoint.
func managerControlGroup(conn *systemdDbus.Conn) (string, error) {
	value, err := conn.GetManagerProperty("ControlGroup")
	if err != nil {
		return "", fmt.Errorf("reading the systemd manager's ControlGroup: %w", err)
	}
	if unquoted, err := strconv.Unquote(value); err == nil {
		value = unquoted
	}
	if !strings.HasPrefix(value, "/") {
		return "", fmt.Errorf("unexpected systemd manager ControlGroup %q", value)
	}
	return value, nil
}

// createCgroupPaths is cgroupV2's, started at the manager's own cgroup when
// the scope belongs to a user's manager: the cgroups above it belong to the
// system manager and are not the user's to write, and systemd has already
// enabled the delegated controllers down to it.
func (c *cgroupSystemd) createCgroupPaths() (bool, error) {
	if c.ManagerRoot == "" {
		return c.cgroupV2.createCgroupPaths()
	}
	rel, err := filepath.Rel(c.ManagerRoot, c.Path)
	if err != nil || rel == ".." || strings.HasPrefix(rel, "../") {
		return false, fmt.Errorf("cgroup %q is not under its manager's cgroup %q", c.Path, c.ManagerRoot)
	}
	sub := c.cgroupV2
	sub.Mountpoint = filepath.Join(c.Mountpoint, c.ManagerRoot)
	sub.Path = "/" + rel
	sub.Own = nil
	// A user's manager has only the controllers the system delegated to it,
	// and enabling any other in its subtree fails with ENOENT.
	delegated, err := os.ReadFile(filepath.Join(sub.Mountpoint, controllersFile))
	if err != nil {
		return false, err
	}
	available := make(map[string]bool)
	for _, name := range strings.Fields(string(delegated)) {
		available[name] = true
	}
	sub.Controllers = nil
	for _, name := range c.Controllers {
		if available[name] {
			sub.Controllers = append(sub.Controllers, name)
		}
	}
	created, err := sub.createCgroupPaths()
	c.Own = append(c.Own, sub.Own...)
	return created, err
}
