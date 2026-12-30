// Copyright 2018 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package cmd

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"golang.org/x/sys/unix"
	"gvisor.dev/gvisor/pkg/log"
	"gvisor.dev/gvisor/runsc/specutils"
)

// absBundleDir returns `bundleDir` as an absolute, symlink-resolved path.
// If `bundleDir` is empty, return current working directory.
func absBundleDir(bundleDir string) (string, error) {
	if bundleDir != "" {
		if fastErr := checkSymlinkFreeDir(bundleDir); fastErr != nil {
			resolved, err := evalSymlinks(bundleDir)
			if err != nil {
				return "", fmt.Errorf("resolving bundle directory %q: %w", bundleDir, err)
			}
			log.Warningf("PERF: Slow resolution of bundle directory path %q to %q, because the fast check failed: %v. This slows down gVisor startup.", bundleDir, resolved, fastErr)
			bundleDir = resolved
		}
	}
	if filepath.IsAbs(bundleDir) {
		return filepath.Clean(bundleDir), nil
	}
	// Using `unix.Getwd` here over the `os.*` version to return the raw
	// path without symlinks.
	wd, err := ignoringEINTR(unix.Getwd)
	if err != nil {
		return "", fmt.Errorf("getting current working directory: %w", err)
	}
	// If there is a mount over the working directory or over an ancestor of it, `wd`'s path refers to another file, or the same file through a symlink in that mount.
	if err := checkSymlinkFreeDir(wd); err != nil {
		return "", fmt.Errorf("checking that current working directory path %q is a directory reached without a symlink: %w", wd, err)
	}
	if err := checkSameFile(wd, "."); err != nil {
		return "", fmt.Errorf("checking current working directory: %w", err)
	}
	return filepath.Join(wd, bundleDir), nil
}

// ignoringEINTR calls `f` until it returns something else than `EINTR`.
func ignoringEINTR[T any](f func() (T, error)) (T, error) {
	for {
		v, err := f()
		if err != unix.EINTR {
			return v, err
		}
	}
}

// checkSymlinkFreeDir fails if `path` is not a directory that the kernel
// reaches without symlink resolution.
func checkSymlinkFreeDir(path string) error {
	// This open never succeeds, but we use its return code:
	// - `O_WRONLY` fails with `EISDIR` on a directory.
	// - `O_DIRECTORY` fails with `ENOTDIR` on other files.
	how := unix.OpenHow{Flags: unix.O_WRONLY | unix.O_DIRECTORY | unix.O_CLOEXEC, Resolve: unix.RESOLVE_NO_SYMLINKS}
	fd, err := ignoringEINTR(func() (int, error) { return unix.Openat2(unix.AT_FDCWD, path, &how) })
	if err == unix.ENOSYS {
		// Older hosts can pin and check each component separately.
		_, err := ignoringEINTR(func() (int, error) { return 0, specutils.CheckBundleDirNoSymlinks(path) })
		return err
	}
	if err == unix.EISDIR {
		return nil
	}
	if err == nil {
		_ = unix.Close(fd)
		return fmt.Errorf("open for writing succeeded")
	}
	return err
}

// statx returns the fields of `path` that identify a file.
func statx(path string, flags int) (*unix.Statx_t, error) {
	const mask = unix.STATX_INO | unix.STATX_MNT_ID
	stat, err := ignoringEINTR(func() (*unix.Statx_t, error) {
		var stat unix.Statx_t
		return &stat, unix.Statx(unix.AT_FDCWD, path, flags|unix.AT_NO_AUTOMOUNT, mask, &stat)
	})
	if err == unix.ENOSYS || (err == nil && stat.Mask&unix.STATX_MNT_ID == 0) {
		return statFromFD(path, flags)
	}
	if err != nil {
		return nil, fmt.Errorf("statx %q: %w", path, err)
	}
	if stat.Mask&mask != mask {
		return nil, fmt.Errorf("statx of %q gives no inode number or mount ID", path)
	}
	return stat, nil
}

// statFromFD obtains the mount ID on hosts without STATX_MNT_ID. Read
// both identifiers from the same pinned file, even if the path changes.
func statFromFD(path string, flags int) (*unix.Statx_t, error) {
	openFlags := unix.O_PATH | unix.O_CLOEXEC
	if flags&unix.AT_SYMLINK_NOFOLLOW != 0 {
		openFlags |= unix.O_NOFOLLOW
	}
	fd, err := ignoringEINTR(func() (int, error) { return unix.Open(path, openFlags, 0) })
	if err != nil {
		return nil, err
	}
	defer unix.Close(fd)
	var st unix.Stat_t
	if err := unix.Fstat(fd, &st); err != nil {
		return nil, err
	}
	info, err := os.ReadFile(fmt.Sprintf("/proc/self/fdinfo/%d", fd))
	if err != nil {
		return nil, err
	}
	for line := range strings.SplitSeq(string(info), "\n") {
		if value, ok := strings.CutPrefix(line, "mnt_id:"); ok {
			id, err := strconv.ParseUint(strings.TrimSpace(value), 10, 64)
			if err != nil {
				return nil, err
			}
			return &unix.Statx_t{
				Mask:      unix.STATX_INO | unix.STATX_MNT_ID,
				Ino:       st.Ino,
				Dev_major: unix.Major(st.Dev),
				Dev_minor: unix.Minor(st.Dev),
				Mnt_id:    id,
			}, nil
		}
	}
	return nil, fmt.Errorf("no mount ID for %q in fdinfo", path)
}

// checkSameFile fails if `resolved` is not the file that `path` refers to.
// This happens when a mount hides the file that `path` names, and with some
// `/proc` links such as `/proc/<pid>/root` which can be wrong when crossing
// mount namespaces.
// Does not follow symlinks at the end of `resolved`.
func checkSameFile(resolved, path string) error {
	resolvedStat, err := statx(resolved, unix.AT_SYMLINK_NOFOLLOW)
	if err != nil {
		return err
	}
	pathStat, err := statx(path, 0)
	if err != nil {
		return err
	}
	if resolvedStat.Mnt_id != pathStat.Mnt_id || resolvedStat.Ino != pathStat.Ino || resolvedStat.Dev_major != pathStat.Dev_major || resolvedStat.Dev_minor != pathStat.Dev_minor {
		return fmt.Errorf("%q and %q are not the same file on the same mount", resolved, path)
	}
	return nil
}

// evalSymlinks is like `filepath.EvalSymlinks` but safer and with
// fewer syscalls.
// Fails if the returned path is not the file that `path` refers to.
func evalSymlinks(path string) (string, error) {
	dest := "."
	if filepath.IsAbs(path) {
		dest = "/"
	}
	var links int
	for rest := path; rest != ""; {
		var name string
		name, rest, _ = strings.Cut(rest, "/")
		switch name {
		case "", ".":
			continue
		case "..":
			// `dest` has no symlinks.
			// Its parent directory is its parent in the text.
			dest = filepath.Join(dest, "..")
			continue
		}
		next := filepath.Join(dest, name)
		target, err := os.Readlink(next)
		if errors.Is(err, unix.EINVAL) { // Not a symlink.
			dest = next
			continue
		}
		if err != nil {
			return "", fmt.Errorf("readlink %q: %w", next, errors.Unwrap(err))
		}
		if links++; links > 40 { // The kernel's limit.
			return "", fmt.Errorf("readlink %q: %w", next, unix.ELOOP)
		}
		rest = target + "/" + rest
		if filepath.IsAbs(target) {
			dest = "/"
		}
		// One call resolves the remaining path if it has no more symlinks.
		if left := dest + "/" + rest; checkSymlinkFreeDir(left) == nil {
			dest = filepath.Clean(left)
			break
		}
	}
	if err := checkSameFile(dest, path); err != nil {
		return "", err
	}
	return dest, nil
}
