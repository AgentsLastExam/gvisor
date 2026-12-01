// Copyright 2026 The gVisor Authors.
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

package nvproxy

import (
	"math"
	"testing"

	"golang.org/x/sys/unix"
	"gvisor.dev/gvisor/pkg/abi/nvgpu"
	"gvisor.dev/gvisor/pkg/context"
	"gvisor.dev/gvisor/pkg/hostarch"
	"gvisor.dev/gvisor/pkg/sentry/memmap"
	"gvisor.dev/gvisor/pkg/sync"
)

const (
	kib = uint64(1) << 10
	mib = uint64(1) << 20
)

func h(v uint32) nvgpu.Handle {
	return nvgpu.Handle{Val: v}
}

func newVidmemNVP(limit uint64) *nvproxy {
	return &nvproxy{
		clients:       make(map[nvgpu.Handle]*rootClient),
		vidmemLimit:   limit,
		vidmemUsed:    make(map[uint32]uint64),
		vidmemCharges: make(map[*vidmemCharge]struct{}),
	}
}

func newVidmemFI(nvp *nvproxy) *frontendIoctlState {
	return &frontendIoctlState{
		fd:  &frontendFD{dev: &frontendDevice{nvp: nvp}, hostFD: -1},
		ctx: context.Background(),
	}
}

// addClient adds a client with handle hClient and, for each device instance
// in gpus, a device with handle hClient+1+i and a subdevice with handle
// hClient+0x100+i.
func addClient(nvp *nvproxy, hClient uint32, gpus ...uint32) *rootClient {
	ctx := context.Background()
	client := &rootClient{
		resources: make(map[nvgpu.Handle]*object),
		params:    capturedRmAllocParams{fd: &frontendFD{}},
	}
	nvp.clients[h(hClient)] = client
	client.objsMu.Lock()
	defer client.objsMu.Unlock()
	nvp.objAdd(ctx, client, h(hClient), nvgpu.NV01_ROOT_CLIENT, client, h(0))
	for i, gpu := range gpus {
		hDev := h(hClient + 1 + uint32(i))
		addDevice(nvp, client, hDev, gpu)
		nvp.objAdd(ctx, client, h(hClient+0x100+uint32(i)), nvgpu.NV20_SUBDEVICE_0, &rmAllocObject{}, hDev)
	}
	return client
}

// addDevice adds a device with handle hDev and device instance gpu to client.
//
// Precondition: client.objsMu must be locked.
func addDevice(nvp *nvproxy, client *rootClient, hDev nvgpu.Handle, gpu uint32) {
	params := nvgpu.NV0080_ALLOC_PARAMETERS{DeviceID: gpu}
	buf := make([]byte, params.SizeBytes())
	params.MarshalBytes(buf)
	nvp.objAdd(context.Background(), client, hDev, nvgpu.NV01_DEVICE_0, &rmAllocObject{params: capturedRmAllocParams{allocParams: buf}}, client.handle)
}

// allocFlags allocates device memory with handle hMem, parent hParent and the
// given flags in client as rmAllocLocalUser does, for a request of requested
// bytes that the driver allocates as allocated bytes, or fails if allocated is
// 0. It returns the status of the allocation.
func allocFlags(nvp *nvproxy, client *rootClient, hParent, hMem nvgpu.Handle, flags uint32, requested, allocated uint64) uint32 {
	fi := newVidmemFI(nvp)
	a := vidmemAlloc{nvp: nvp}
	checkLocked, addObjLocked := vidmemLocalUserCallbacks[nvgpu.NV_MEMORY_ALLOCATION_PARAMS](&a)
	ioctlParams := nvgpu.NVOS64_PARAMETERS{
		HRoot:         client.handle,
		HObjectParent: hParent,
		HObjectNew:    hMem,
		HClass:        nvgpu.NV01_MEMORY_LOCAL_USER,
	}
	params := nvgpu.NV_MEMORY_ALLOCATION_PARAMS{Flags: flags, Size: requested}
	// As rmAllocInvokeChecked does.
	client.objsMu.Lock()
	ioctlParams.Status = checkLocked(fi, client, &ioctlParams, &params)
	if ioctlParams.Status == nvgpu.NV_OK {
		// The driver allocates.
		if allocated == 0 {
			ioctlParams.Status = nvgpu.NV_ERR_NO_MEMORY
		} else {
			params.Size = allocated
			addObjLocked(fi, client, &ioctlParams, nvgpu.RS_ACCESS_MASK{}, &params)
		}
	}
	client.objsMu.Unlock()
	a.done(fi.ctx)
	return ioctlParams.Status
}

// alloc is allocFlags without flags. It returns false if the allocation
// failed.
func alloc(t *testing.T, nvp *nvproxy, client *rootClient, hParent, hMem nvgpu.Handle, requested, allocated uint64) bool {
	t.Helper()
	return allocFlags(nvp, client, hParent, hMem, 0, requested, allocated) == nvgpu.NV_OK
}

func free(nvp *nvproxy, client *rootClient, hObj nvgpu.Handle) {
	client.objsMu.Lock()
	releases := nvp.objFree(context.Background(), client, hObj)
	client.objsMu.Unlock()
	for _, release := range releases {
		release()
	}
}

func dup(nvp *nvproxy, dst, src *rootClient, hDst, hParentDst, hSrc nvgpu.Handle) {
	src.objsMu.Lock()
	dst.objsMu.Lock()
	nvp.objDup(context.Background(), dst, src, hDst, hParentDst, hSrc)
	dst.objsMu.Unlock()
	src.objsMu.Unlock()
}

func tracked(client *rootClient, hObj nvgpu.Handle) *object {
	client.objsMu.Lock()
	defer client.objsMu.Unlock()
	return client.resources[hObj]
}

// checkUsed checks the charges on each GPU, and that they add up.
func checkUsed(t *testing.T, nvp *nvproxy, want map[uint32]uint64) {
	t.Helper()
	nvp.vidmemMu.Lock()
	defer nvp.vidmemMu.Unlock()
	sums := make(map[uint32]uint64)
	for c := range nvp.vidmemCharges {
		if c.refs <= 0 {
			t.Errorf("charge %+v is registered without holders", *c)
		}
		if c.parts != nil {
			t.Errorf("charge %+v that holds others is registered", *c)
		}
		sums[c.gpu] += c.size
	}
	for gpu, used := range nvp.vidmemUsed {
		if sums[gpu] != used {
			t.Errorf("device instance %d: charges add up to %d, but %d is used", gpu, sums[gpu], used)
		}
		if used > nvp.vidmemLimit {
			t.Errorf("device instance %d: %d used beyond the limit %d", gpu, used, nvp.vidmemLimit)
		}
	}
	for gpu := range sums {
		if _, ok := nvp.vidmemUsed[gpu]; !ok {
			t.Errorf("device instance %d: charges add up to %d, but none is used", gpu, sums[gpu])
		}
	}
	for gpu, w := range want {
		if got := nvp.vidmemUsed[gpu]; got != w {
			t.Errorf("device instance %d: %d used, want %d", gpu, got, w)
		}
	}
	for gpu, got := range nvp.vidmemUsed {
		if _, ok := want[gpu]; !ok {
			t.Errorf("device instance %d: %d used, want 0", gpu, got)
		}
	}
}

// fakeRMFree replaces the driver's NV_ESC_RM_FREE for the duration of a test
// and returns the handles it frees.
func fakeRMFree(t *testing.T, status uint32) *[]nvgpu.Handle {
	var freed []nvgpu.Handle
	orig := vidmemRMFree
	vidmemRMFree = func(fd *frontendFD, hClient, hParent, h nvgpu.Handle) (uint32, error) {
		freed = append(freed, h)
		return status, nil
	}
	t.Cleanup(func() { vidmemRMFree = orig })
	return &freed
}

// openHostFD returns a host file descriptor for a memmap file to close.
func openHostFD(t *testing.T) int {
	t.Helper()
	fd, err := unix.Open("/dev/null", unix.O_RDONLY|unix.O_CLOEXEC, 0)
	if err != nil {
		t.Fatalf("open /dev/null: %v", err)
	}
	return fd
}

// newUVMFile returns the memmap file of an open UVM file.
func newUVMFile(t *testing.T, nvp *nvproxy) *uvmFDMemmapFile {
	t.Helper()
	mf := &uvmFDMemmapFile{nvp: nvp}
	mf.SetFD(openHostFD(t))
	mf.RequireAddrEqualsFileOffset()
	return mf
}

// newFrontendFile returns the memmap file of an open frontend file.
func newFrontendFile(t *testing.T) *frontendFDMemmapFile {
	t.Helper()
	mf := &frontendFDMemmapFile{}
	mf.SetFD(openHostFD(t))
	return mf
}

// releaseFrontendFile does what frontendFD.Release does to the memmap file of
// a frontend file through which clients were allocated.
func releaseFrontendFile(nvp *nvproxy, mf *frontendFDMemmapFile, clients ...*rootClient) {
	mf.MmapFileRefs.Closer = mf
	mf.nvp = nvp
	mf.clients = make(map[*rootClient]struct{})
	for _, c := range clients {
		mf.clients[c] = struct{}{}
	}
	mf.MappableRelease()
}

// mapUVM records a mapping of the memory with handle hMem in client at
// [start, start+size) on gpus in the VA space of mf, as
// UVM_MAP_EXTERNAL_ALLOCATION does when the driver succeeds.
func mapUVM(nvp *nvproxy, mf *uvmFDMemmapFile, client *rootClient, hMem nvgpu.Handle, start, size uint64, gpus ...nvgpu.NvUUID) {
	attrs := make([]nvgpu.UvmGpuMappingAttributes, len(gpus))
	for i, gpu := range gpus {
		attrs[i].GPUUUID = gpu
	}
	nvp.vidmemUVMMapExternal(context.Background(), mf, client.handle, hMem, start, size, attrs, func() bool { return true })
}

func TestVidmemFootprint(t *testing.T) {
	for _, tc := range []struct {
		size uint64
		want uint64
		ok   bool
	}{
		{0, 0, true},
		{1, 64 * kib, true},
		{4 * kib, 64 * kib, true},
		{64 * kib, 64 * kib, true},
		{64*kib + 1, 128 * kib, true},
		{2 * mib, 2 * mib, true},
		{512 * mib, 512 * mib, true},
		{^uint64(0) - 64*kib + 1, ^uint64(0) - 64*kib + 1, true},
		{^uint64(0) - 64*kib + 2, 0, false},
		{^uint64(0), 0, false},
	} {
		got, ok := vidmemFootprint(tc.size)
		if got != tc.want || ok != tc.ok {
			t.Errorf("vidmemFootprint(%#x) = %#x, %t; want %#x, %t", tc.size, got, ok, tc.want, tc.ok)
		}
	}
}

func TestVidmemChargeAndRefuse(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 3, 5)
	dev3, subdev5 := h(0x1001), h(0x1101)

	// A 4 KiB allocation takes 64 KiB.
	if !alloc(t, nvp, client, dev3, h(0x2000), 4*kib, 4*kib) {
		t.Fatal("4 KiB refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{3: 64 * kib})
	// Up to the limit, by subdevice too, and on another GPU.
	if !alloc(t, nvp, client, dev3, h(0x2001), 2*mib-64*kib, 2*mib-64*kib) {
		t.Fatal("allocation up to the limit refused")
	}
	if !alloc(t, nvp, client, subdev5, h(0x2002), 2*mib, 2*mib) {
		t.Fatal("allocation on another GPU refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{3: 2 * mib, 5: 2 * mib})
	// Beyond it, refused before calling the driver.
	freed := fakeRMFree(t, nvgpu.NV_OK)
	if status := allocFlags(nvp, client, dev3, h(0x2003), 0, 1, 1); status != nvgpu.NV_ERR_NO_MEMORY {
		t.Errorf("allocation beyond the limit: status %#x, want NV_ERR_NO_MEMORY", status)
	}
	if alloc(t, nvp, client, dev3, h(0x2003), ^uint64(0), ^uint64(0)) {
		t.Error("allocation of 2^64-1 bytes succeeded")
	}
	if len(*freed) != 0 {
		t.Errorf("freed %v, want nothing", *freed)
	}
	if tracked(client, h(0x2003)) != nil {
		t.Error("refused allocation is tracked")
	}
	checkUsed(t, nvp, map[uint32]uint64{3: 2 * mib, 5: 2 * mib})
	// Freeing returns the memory.
	free(nvp, client, h(0x2001))
	checkUsed(t, nvp, map[uint32]uint64{3: 64 * kib, 5: 2 * mib})
	if !alloc(t, nvp, client, dev3, h(0x2003), mib, mib) {
		t.Error("allocation after a free refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{3: mib + 64*kib, 5: 2 * mib})
}

func TestVidmemDriverFailure(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 0)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	// The driver fails an allocation that nvproxy charged beforehand: the
	// charge is released.
	if status := allocFlags(nvp, client, h(0x1001), h(0x2001), 0, mib, 0); status != nvgpu.NV_ERR_NO_MEMORY {
		t.Errorf("status %#x, want the driver's NV_ERR_NO_MEMORY", status)
	}
	if tracked(client, h(0x2001)) != nil {
		t.Error("failed allocation is tracked")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
}

func TestVidmemFixedAddressRefused(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 0)
	if status := allocFlags(nvp, client, h(0x1001), h(0x2000), nvgpu.NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE, 64*kib, 64*kib); status != nvgpu.NV_ERR_NOT_SUPPORTED {
		t.Errorf("fixed-address allocation: status %#x, want NV_ERR_NOT_SUPPORTED", status)
	}
	if tracked(client, h(0x2000)) != nil {
		t.Error("refused allocation is tracked")
	}
	// Likewise by NV_ESC_RM_VID_HEAP_CONTROL.
	a := vidmemAlloc{nvp: nvp}
	client.objsMu.Lock()
	status := a.checkHeapLocked(context.Background(), client, h(0x1001), &nvgpu.NVOS32AllocSize{Flags: nvgpu.NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE, Size: 64 * kib})
	client.objsMu.Unlock()
	a.done(context.Background())
	if status != nvgpu.NV_ERR_NOT_SUPPORTED {
		t.Errorf("fixed-address NVOS32_FUNCTION_ALLOC_SIZE: status %#x, want NV_ERR_NOT_SUPPORTED", status)
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemHeapAlloc(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 0)
	ctx := context.Background()
	const (
		sysmem = nvgpu.NVOS32_ATTR_LOCATION_MASK << nvgpu.NVOS32_ATTR_LOCATION_SHIFT // not vidmem
		egm    = nvgpu.NVOS32_ATTR2_USE_EGM_TRUE << nvgpu.NVOS32_ATTR2_USE_EGM_SHIFT
	)
	// heapAlloc allocates as rmVidHeapControlAllocSize does, as size bytes
	// that the driver allocates as allocated bytes.
	heapAlloc := func(p nvgpu.NVOS32AllocSize, allocated uint64) uint32 {
		fi := newVidmemFI(nvp)
		a := vidmemAlloc{nvp: nvp}
		client.objsMu.Lock()
		defer func() {
			client.objsMu.Unlock()
			a.done(ctx)
		}()
		if status := a.checkHeapLocked(ctx, client, h(0x1001), &p); status != nvgpu.NV_OK {
			return status
		}
		p.Size = allocated
		if a.charge == nil {
			nvp.objAdd(ctx, client, p.HMemory, nvgpu.NV01_MEMORY_SYSTEM, &miscObject{}, h(0x1001))
			return nvgpu.NV_OK
		}
		return a.addHeapLocked(fi, client, h(0x1001), nvgpu.NV01_MEMORY_LOCAL_USER, &p)
	}
	// Virtual, system and EGM memory are not charged.
	for _, p := range []nvgpu.NVOS32AllocSize{
		{HMemory: h(0x2000), Flags: nvgpu.NVOS32_ALLOC_FLAGS_VIRTUAL, Size: 4 * mib},
		{HMemory: h(0x2001), Attr: sysmem, Size: 4 * mib},
		{HMemory: h(0x2002), Attr2: egm, Size: 4 * mib},
	} {
		if status := heapAlloc(p, p.Size); status != nvgpu.NV_OK {
			t.Errorf("%+v: status %#x", p, status)
		}
	}
	checkUsed(t, nvp, nil)
	// Device memory is, as the driver sizes it.
	if status := heapAlloc(nvgpu.NVOS32AllocSize{HMemory: h(0x2003), Size: 100 * kib}, 128*kib); status != nvgpu.NV_OK {
		t.Fatalf("100 KiB: status %#x", status)
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 128 * kib})
	if status := heapAlloc(nvgpu.NVOS32AllocSize{HMemory: h(0x2004), Size: 2 * mib}, 2*mib); status != nvgpu.NV_ERR_NO_MEMORY {
		t.Errorf("2 MiB beyond the limit: status %#x, want NV_ERR_NO_MEMORY", status)
	}
	freed := fakeRMFree(t, nvgpu.NV_OK)
	if status := heapAlloc(nvgpu.NVOS32AllocSize{HMemory: h(0x2004), Size: 64 * kib}, 2*mib); status != nvgpu.NV_ERR_NO_MEMORY {
		t.Errorf("allocation the driver rounded beyond the limit: status %#x, want NV_ERR_NO_MEMORY", status)
	}
	if len(*freed) != 1 || (*freed)[0] != h(0x2004) {
		t.Errorf("freed %v, want [%v]", *freed, h(0x2004))
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 128 * kib})
	free(nvp, client, h(0x2003))
	checkUsed(t, nvp, nil)
}

func TestVidmemUnknownGPU(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 0)
	ctx := context.Background()
	client.objsMu.Lock()
	// A duplicated device is tracked without its device instance.
	nvp.objAdd(ctx, client, h(0x1800), nvgpu.NV01_DEVICE_0, &miscObject{}, h(0x1000))
	// Memory is not a device.
	nvp.objAdd(ctx, client, h(0x1801), nvgpu.NV01_MEMORY_SYSTEM, &rmAllocObject{}, h(0x1001))
	client.objsMu.Unlock()
	for _, parent := range []nvgpu.Handle{h(0x1800), h(0x1801), h(0x1000), h(0x9999)} {
		if alloc(t, nvp, client, parent, h(0x2000), 4*kib, 4*kib) {
			t.Errorf("allocation with parent %v succeeded", parent)
		}
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemSettleBeyondLimit(t *testing.T) {
	nvp := newVidmemNVP(2 * mib)
	client := addClient(nvp, 0x1000, 0)
	dev := h(0x1001)
	if !alloc(t, nvp, client, dev, h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}

	// The driver rounds 768 KiB up to a 2 MiB page: freed and refused.
	freed := fakeRMFree(t, nvgpu.NV_OK)
	if alloc(t, nvp, client, dev, h(0x2001), 768*kib, 2*mib) {
		t.Error("allocation that the driver rounded beyond the limit succeeded")
	}
	if len(*freed) != 1 || (*freed)[0] != h(0x2001) {
		t.Errorf("freed %v, want [%v]", *freed, h(0x2001))
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	if tracked(client, h(0x2001)) != nil {
		t.Error("refused allocation is tracked")
	}

	// Rounding within the limit is charged.
	if !alloc(t, nvp, client, dev, h(0x2002), 100*kib, 512*kib) {
		t.Error("allocation rounded within the limit refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib + 512*kib})

	// If the driver cannot free it, the memory stays charged.
	fakeRMFree(t, nvgpu.NV_ERR_INVALID_OBJECT_HANDLE)
	if !alloc(t, nvp, client, dev, h(0x2003), 64*kib, 2*mib) {
		t.Error("allocation the driver failed to free was refused")
	}
	nvp.vidmemMu.Lock()
	if got, want := nvp.vidmemUsed[0], 3*mib+512*kib; got != want {
		t.Errorf("%d used, want %d", got, want)
	}
	nvp.vidmemMu.Unlock()
	free(nvp, client, h(0x2003))
	checkUsed(t, nvp, map[uint32]uint64{0: mib + 512*kib})
}

func TestVidmemDuplicate(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	src := addClient(nvp, 0x1000, 0)
	dst := addClient(nvp, 0x3000, 0)
	if !alloc(t, nvp, src, h(0x1001), h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	dup(nvp, dst, src, h(0x4000), h(0x3001), h(0x2000))
	dup(nvp, dst, src, h(0x4001), h(0x3001), h(0x2000))
	// A duplicate with a null handle takes no reference.
	dup(nvp, dst, src, h(nvgpu.NV01_NULL_OBJECT), h(0x3001), h(0x2000))
	free(nvp, src, h(0x2000))
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	free(nvp, dst, h(0x4000))
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	free(nvp, dst, h(0x4001))
	checkUsed(t, nvp, nil)
}

func TestVidmemReleaseWithParentAndClient(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0, 1)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) ||
		!alloc(t, nvp, client, h(0x1100), h(0x2001), mib, mib) ||
		!alloc(t, nvp, client, h(0x1002), h(0x2002), mib, mib) {
		t.Fatal("allocation refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib, 1: mib})
	// Freeing a device frees the memory under it and its subdevice.
	free(nvp, client, h(0x1001))
	checkUsed(t, nvp, map[uint32]uint64{1: mib})
	// Freeing the client, as when its file is closed, frees the rest.
	free(nvp, client, h(0x1000))
	checkUsed(t, nvp, nil)
}

func TestVidmemHandleReused(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0, 0)
	ctx := context.Background()
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	// The driver reuses the handle of memory that nvproxy did not see freed.
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 2*mib, 2*mib) {
		t.Fatal("2 MiB refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	client.objsMu.Lock()
	nvp.objAdd(ctx, client, h(0x2000), nvgpu.NV01_MEMORY_SYSTEM, &miscObject{}, h(0x1001))
	client.objsMu.Unlock()
	checkUsed(t, nvp, nil)
	// Reused again, under another device.
	if !alloc(t, nvp, client, h(0x1002), h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	// Freeing the former parent leaves the new object alone.
	free(nvp, client, h(0x1001))
	if o := tracked(client, h(0x2000)); o == nil || o.parent != h(0x1002) {
		t.Fatalf("object under the other device untracked by freeing the former parent: %+v", o)
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	free(nvp, client, h(0x1002))
	checkUsed(t, nvp, nil)
	client.objsMu.Lock()
	n := len(client.resources)
	client.objsMu.Unlock()
	if n != 1 {
		t.Errorf("%d objects tracked after freeing the devices, want 1 (the client)", n)
	}
}

func TestVidmemHandleReusedFreesDependents(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	other := addClient(nvp, 0x3000, 0)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) ||
		!alloc(t, nvp, client, h(0x1100), h(0x2001), 2*mib, 2*mib) {
		t.Fatal("allocation refused")
	}
	dup(nvp, other, client, h(0x4000), h(0x3001), h(0x2000))
	// The driver reuses the device's handle: it freed the device, and the
	// subdevice and memory under it, of which only the duplicate keeps
	// memory.
	client.objsMu.Lock()
	addDevice(nvp, client, h(0x1001), 0)
	client.objsMu.Unlock()
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	// It reuses the memory's handle too: the charge that the duplicate holds
	// is not released again.
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 64*kib, 64*kib) {
		t.Fatal("64 KiB refused")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib + 64*kib})
	free(nvp, other, h(0x4000))
	checkUsed(t, nvp, map[uint32]uint64{0: 64 * kib})
	free(nvp, client, h(0x1000))
	checkUsed(t, nvp, nil)
}

func TestVidmemExportImport(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	exporter := addClient(nvp, 0x1000, 0)
	importer := addClient(nvp, 0x3000, 0)
	fi := newVidmemFI(nvp)
	mf := &frontendFDMemmapFile{nvp: nvp, hostFD: -1}
	if !alloc(t, nvp, exporter, h(0x1001), h(0x2000), mib, mib) ||
		!alloc(t, nvp, exporter, h(0x1001), h(0x2001), 2*mib, 2*mib) {
		t.Fatal("allocation refused")
	}
	// Export to slots 3 and 4, and 0, as the controls record it.
	p := nvgpu.NV0000_CTRL_OS_UNIX_EXPORT_OBJECTS_TO_FD_PARAMS{NumObjects: 2, Index: 3}
	p.Objects[0], p.Objects[1] = h(0x2000), h(0x2001)
	exporter.objsMu.Lock()
	vidmemExportObjectsToFD(fi, exporter, mf, &p)
	exporter.objsMu.Unlock()
	if len(mf.vidmemExports) != 2 || mf.vidmemExports[3].charge == nil || mf.vidmemExports[4].charge == nil {
		t.Fatalf("exports %v, want slots 3 and 4", mf.vidmemExports)
	}
	exporter.objsMu.Lock()
	nvp.vidmemExportLocked(fi.ctx, exporter, mf, 0, h(0x1001)) // not memory
	exporter.objsMu.Unlock()
	// The exporter frees its handles: the export keeps the memory.
	free(nvp, exporter, h(0x2000))
	free(nvp, exporter, h(0x2001))
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	// Import slots 3 and 0.
	ip := nvgpu.NV0000_CTRL_OS_UNIX_IMPORT_OBJECTS_FROM_FD_PARAMS{NumObjects: 2, Index: 3, HParent: h(0x3001)}
	ip.Objects[0] = h(0x4003)
	importer.objsMu.Lock()
	vidmemImportObjectsFromFD(fi, importer, mf, &ip)
	nvp.vidmemImportLocked(fi.ctx, importer, mf, 0, h(0x3001), h(0x4000))
	importer.objsMu.Unlock()
	// Overwriting slot 4 releases its memory.
	exporter.objsMu.Lock()
	nvp.vidmemExportLocked(fi.ctx, exporter, mf, 4, h(nvgpu.NV01_NULL_OBJECT))
	exporter.objsMu.Unlock()
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	// Closing the export keeps the import's memory.
	if err := mf.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	if tracked(importer, h(0x4000)) != nil {
		t.Error("import of an uncharged object is tracked")
	}
	free(nvp, importer, h(0x4003))
	checkUsed(t, nvp, nil)
}

func TestVidmemFDControl(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	ctx := context.Background()
	for _, ok := range []bool{true, false} {
		updated := false
		if !nvp.vidmemFDControl(ctx, h(0x1000), func() bool {
			// The control runs serialized, with the client locked.
			if nvp.vidmemFDMu.TryLock() {
				nvp.vidmemFDMu.Unlock()
				t.Error("control invoked without vidmemFDMu")
			}
			if client.objsMu.mu.TryLock() {
				client.objsMu.mu.Unlock()
				t.Error("control invoked with the client unlocked")
			}
			return ok
		}, func(c *rootClient) {
			if c != client {
				t.Errorf("updated client %p, want %p", c, client)
			}
			updated = true
		}) {
			t.Error("known client refused")
		}
		if updated != ok {
			t.Errorf("control returned %t, but update ran: %t", ok, updated)
		}
	}
	if nvp.vidmemFDControl(ctx, h(0x9999), func() bool {
		t.Error("control invoked for an unknown client")
		return true
	}, func(*rootClient) {}) {
		t.Error("unknown client accepted")
	}
}

func TestVidmemRegisterFDHold(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	ctl, dev := newFrontendFile(t), newFrontendFile(t)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 2*mib, 2*mib) {
		t.Fatal("2 MiB refused")
	}
	exporter := addClient(nvp, 0x3000, 0)
	if !alloc(t, nvp, exporter, h(0x3001), h(0x4000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	exporter.objsMu.Lock()
	nvp.vidmemExportLocked(context.Background(), exporter, ctl, 0, h(0x4000))
	exporter.objsMu.Unlock()
	free(nvp, exporter, h(0x4000))
	// NV_ESC_REGISTER_FD registers dev with ctl, through which the client
	// was allocated and to which the memory was exported.
	dev.vidmemHold(ctl)
	// Closing ctl keeps its host file, clients and exports while dev holds
	// it.
	releaseFrontendFile(nvp, ctl, client)
	if ctl.hostFD < 0 {
		t.Error("held file closed")
	}
	if tracked(client, h(0x2000)) == nil {
		t.Error("client of the held file untracked")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	// Closing dev releases them.
	releaseFrontendFile(nvp, dev)
	if dev.hostFD >= 0 || ctl.hostFD >= 0 {
		t.Errorf("host files %d and %d still open", dev.hostFD, ctl.hostFD)
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemHolders(t *testing.T) {
	nvp := newVidmemNVP(8 * mib)
	client := addClient(nvp, 0x1000, 0)
	other := addClient(nvp, 0x3000, 0)
	fi := newVidmemFI(nvp)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) ||
		!alloc(t, nvp, client, h(0x1001), h(0x2001), 2*mib, 2*mib) ||
		!alloc(t, nvp, client, h(0x1001), h(0x2002), 4*mib, 4*mib) {
		t.Fatal("allocation refused")
	}
	addObj := func(hNew nvgpu.Handle, class nvgpu.ClassID, f func(*nvgpu.NVOS64_PARAMETERS)) {
		ioctlParams := nvgpu.NVOS64_PARAMETERS{HRoot: h(0x1000), HObjectParent: h(0x1100), HObjectNew: hNew, HClass: class}
		client.objsMu.Lock()
		f(&ioctlParams)
		client.objsMu.Unlock()
	}
	// A semaphore surface on two memory objects, one on a single one twice,
	// and a memory mapper on the first surface.
	addObj(h(0x5000), nvgpu.NV_SEMAPHORE_SURFACE, func(ioctlParams *nvgpu.NVOS64_PARAMETERS) {
		vidmemAddHolderObjLocked(vidmemSemaphoreSurfaceMemory)(fi, client, ioctlParams, nvgpu.RS_ACCESS_MASK{}, &nvgpu.NV_SEMAPHORE_SURFACE_ALLOC_PARAMETERS{HSemaphoreMem: h(0x2000), HMaxSubmittedMem: h(0x2001)})
	})
	addObj(h(0x5001), nvgpu.NV_SEMAPHORE_SURFACE, func(ioctlParams *nvgpu.NVOS64_PARAMETERS) {
		vidmemAddHolderObjLocked(vidmemSemaphoreSurfaceMemory)(fi, client, ioctlParams, nvgpu.RS_ACCESS_MASK{}, &nvgpu.NV_SEMAPHORE_SURFACE_ALLOC_PARAMETERS{HSemaphoreMem: h(0x2002), HMaxSubmittedMem: h(0x2002)})
	})
	addObj(h(0x5002), nvgpu.NV_MEMORY_MAPPER, func(ioctlParams *nvgpu.NVOS64_PARAMETERS) {
		p := nvgpu.NV_MEMORY_MAPPER_ALLOCATION_PARAMS_V555{}
		p.HSemaphoreSurface = h(0x5000)
		vidmemAddHolderObjLocked(vidmemMemoryMapperSurfaceV555)(fi, client, ioctlParams, nvgpu.RS_ACCESS_MASK{}, &p)
	})
	// A duplicate of the second surface.
	dup(nvp, other, client, h(0x6000), h(0x3001), h(0x5001))
	// The memory stays while the surfaces hold it.
	for _, hMem := range []nvgpu.Handle{h(0x2000), h(0x2001), h(0x2002)} {
		free(nvp, client, hMem)
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 7 * mib})
	free(nvp, client, h(0x5001))
	checkUsed(t, nvp, map[uint32]uint64{0: 7 * mib})
	free(nvp, other, h(0x6000))
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	// The mapper keeps the first surface's memory after the surface is freed.
	free(nvp, client, h(0x5000))
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	free(nvp, client, h(0x5002))
	checkUsed(t, nvp, nil)
}

func TestVidmemFabric(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	fi := newVidmemFI(nvp)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 2*mib, 2*mib) {
		t.Fatal("2 MiB refused")
	}
	fabric := func(hNew, hVidMem nvgpu.Handle) {
		// map.hVidMem follows alignment, allocSize, pageSize, allocFlags and
		// map.offset.
		var p nvgpu.NV00F8_ALLOCATION_PARAMETERS
		buf := make([]byte, p.SizeBytes())
		hostarch.ByteOrder.PutUint32(buf[40:], hVidMem.Val)
		p.UnmarshalBytes(buf)
		if p.GetHVidMem() != hVidMem {
			t.Fatalf("hVidMem %v, want %v", p.GetHVidMem(), hVidMem)
		}
		ioctlParams := nvgpu.NVOS64_PARAMETERS{HRoot: h(0x1000), HObjectParent: h(0x1001), HObjectNew: hNew, HClass: nvgpu.NV_MEMORY_FABRIC}
		client.objsMu.Lock()
		vidmemAddHolderObjLocked(vidmemFabricMemory)(fi, client, &ioctlParams, nvgpu.RS_ACCESS_MASK{}, &p)
		client.objsMu.Unlock()
	}
	fabric(h(0x2100), h(0x2000))
	// A flexible fabric object has no memory of its own.
	fabric(h(0x2101), h(nvgpu.NV01_NULL_OBJECT))
	free(nvp, client, h(0x2000))
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	free(nvp, client, h(0x2101))
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	free(nvp, client, h(0x2100))
	checkUsed(t, nvp, nil)
}

func TestVidmemUVMMappings(t *testing.T) {
	nvp := newVidmemNVP(8 * mib)
	client := addClient(nvp, 0x1000, 0)
	ctx := context.Background()
	gpu0, gpu1 := nvgpu.NvUUID{0: 1}, nvgpu.NvUUID{0: 2}
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 2*mib, 2*mib) ||
		!alloc(t, nvp, client, h(0x1001), h(0x2001), mib, mib) {
		t.Fatal("allocation refused")
	}
	mf := newUVMFile(t, nvp)
	v := &mf.vidmem
	do := func(f func()) {
		nvp.vidmemMu.Lock()
		defer nvp.vidmemMu.Unlock()
		f()
	}
	const base = 0x7f0000000000
	do(func() { v.createRangeLocked(base, base+16*mib-1) })
	// Map the 2 MiB memory on both GPUs and the 1 MiB memory on gpu0, then
	// free their handles.
	mapUVM(nvp, mf, client, h(0x2000), base, 2*mib, gpu0, gpu1)
	mapUVM(nvp, mf, client, h(0x2001), base+4*mib, mib, gpu0)
	free(nvp, client, h(0x2000))
	free(nvp, client, h(0x2001))
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	// Unmapping the middle of a mapping splits it; the memory stays.
	do(func() { nvp.vidmemUVMUnmapLocked(ctx, v, gpu0, base+mib-64*kib, base+mib+64*kib-1) })
	if got := len(v.mappings[gpu0]); got != 3 {
		t.Errorf("%d mappings on gpu0 after a split, want 3", got)
	}
	// Unmapping on gpu0 leaves the mapping on gpu1.
	do(func() { nvp.vidmemUVMUnmapLocked(ctx, v, gpu0, base, base+2*mib-1) })
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	// UVM_UNREGISTER_GPU_VASPACE removes the mappings on its GPU.
	do(func() { nvp.vidmemUVMRemoveGPULocked(ctx, v, gpu1) })
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	// A mapping over it, of uncharged memory, replaces it.
	do(func() { nvp.vidmemUVMMapLocked(ctx, v, gpu0, base+4*mib-64*kib, base+4*mib+64*kib-1, nil) })
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	do(func() { nvp.vidmemUVMMapLocked(ctx, v, gpu0, base+4*mib, base+5*mib-1, nil) })
	checkUsed(t, nvp, nil)

	// UVM_FREE of an external range removes the mappings in it, and the
	// release of the VA space the rest.
	if !alloc(t, nvp, client, h(0x1001), h(0x2002), mib, mib) ||
		!alloc(t, nvp, client, h(0x1001), h(0x2003), 2*mib, 2*mib) {
		t.Fatal("allocation refused")
	}
	do(func() { v.createRangeLocked(base+32*mib, base+48*mib-1) })
	mapUVM(nvp, mf, client, h(0x2002), base, mib, gpu0)
	mapUVM(nvp, mf, client, h(0x2003), base+32*mib, 2*mib, gpu0)
	free(nvp, client, h(0x2002))
	free(nvp, client, h(0x2003))
	checkUsed(t, nvp, map[uint32]uint64{0: 3 * mib})
	do(func() { nvp.vidmemUVMFreeLocked(ctx, v, base) })
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	// The host file closes when the file is released and its last page
	// reference is dropped.
	fr := memmap.FileRange{Start: base + 32*mib, End: base + 32*mib + uint64(hostarch.PageSize)}
	mf.IncRef(fr, 0)
	mf.MappableRelease()
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	mf.DecRef(fr)
	if mf.FD() >= 0 {
		t.Error("host file still open")
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemUVMMapExternalLocksClient(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	mf := newUVMFile(t, nvp)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	gpus := []nvgpu.UvmGpuMappingAttributes{{GPUUUID: nvgpu.NvUUID{0: 1}}}
	invoked := false
	nvp.vidmemUVMMapExternal(context.Background(), mf, h(0x1000), h(0x2000), 0x7f0000000000, mib, gpus, func() bool {
		// UVM duplicates the memory with the client locked, so that its
		// handle cannot be freed and reused meanwhile.
		if client.objsMu.mu.TryLock() {
			client.objsMu.mu.Unlock()
			t.Error("UVM_MAP_EXTERNAL_ALLOCATION invoked with the client unlocked")
		}
		invoked = true
		return true
	})
	if !invoked {
		t.Fatal("UVM_MAP_EXTERNAL_ALLOCATION not invoked")
	}
	free(nvp, client, h(0x2000))
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	// A failed mapping records nothing.
	if !alloc(t, nvp, client, h(0x1001), h(0x2001), mib, mib) {
		t.Fatal("1 MiB refused")
	}
	nvp.vidmemUVMMapExternal(context.Background(), mf, h(0x1000), h(0x2001), 0x7f0010000000, mib, gpus, func() bool { return false })
	free(nvp, client, h(0x2001))
	checkUsed(t, nvp, map[uint32]uint64{0: mib})
	mf.MappableRelease()
	checkUsed(t, nvp, nil)
}

func TestVidmemUVMMMHold(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	va, mm := newUVMFile(t, nvp), newUVMFile(t, nvp)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), 2*mib, 2*mib) {
		t.Fatal("2 MiB refused")
	}
	mapUVM(nvp, va, client, h(0x2000), 0x7f0000000000, 2*mib, nvgpu.NvUUID{0: 1})
	free(nvp, client, h(0x2000))
	// UVM_MM_INITIALIZE makes mm hold va: closing va keeps its VA space and
	// mappings.
	mm.vidmemHold(va)
	va.MappableRelease()
	if va.FD() < 0 {
		t.Error("held VA space file closed")
	}
	checkUsed(t, nvp, map[uint32]uint64{0: 2 * mib})
	// Closing mm releases them.
	mm.MappableRelease()
	if mm.FD() >= 0 || va.FD() >= 0 {
		t.Errorf("host files %d and %d still open", mm.FD(), va.FD())
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemUVMConcurrentClose(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0)
	for i := 0; i < 20; i++ {
		mf := newUVMFile(t, nvp)
		if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) {
			t.Fatal("1 MiB refused")
		}
		mapUVM(nvp, mf, client, h(0x2000), 0x7f0000000000, mib, nvgpu.NvUUID{0: 1})
		free(nvp, client, h(0x2000))
		// The last page references and the release race to close the host
		// file; the mappings are released once.
		var frs []memmap.FileRange
		for j := uint64(0); j < 8; j++ {
			fr := memmap.FileRange{Start: 0x7f0000000000 + j*uint64(hostarch.PageSize), End: 0x7f0000000000 + (j+1)*uint64(hostarch.PageSize)}
			mf.IncRef(fr, 0)
			frs = append(frs, fr)
		}
		var wg sync.WaitGroup
		for _, fr := range frs {
			wg.Add(1)
			go func() {
				defer wg.Done()
				mf.DecRef(fr)
			}()
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			mf.MappableRelease()
		}()
		wg.Wait()
		if mf.FD() >= 0 {
			t.Fatal("host file still open")
		}
		checkUsed(t, nvp, nil)
	}
}

func TestVidmemAfterLoad(t *testing.T) {
	nvp := newVidmemNVP(4 * mib)
	client := addClient(nvp, 0x1000, 0, 1)
	if !alloc(t, nvp, client, h(0x1001), h(0x2000), mib, mib) ||
		!alloc(t, nvp, client, h(0x1002), h(0x2001), 2*mib, 2*mib) {
		t.Fatal("allocation refused")
	}
	oldIDs := []DeviceRemapID{{Minor: 0, DeviceInstance: 0}, {Minor: 1, DeviceInstance: 1}}
	newIDs := []DeviceRemapID{{Minor: 4, DeviceInstance: 1}, {Minor: 5, DeviceInstance: 7}}
	dr, err := MakeDeviceRemapping(oldIDs, newIDs)
	if err != nil {
		t.Fatal(err)
	}
	nvp.vidmemAfterLoad(dr)
	checkUsed(t, nvp, map[uint32]uint64{1: mib, 7: 2 * mib})
	free(nvp, client, h(0x2001))
	checkUsed(t, nvp, map[uint32]uint64{1: mib})

	// A restored nvproxy without charges gets usable maps.
	empty := &nvproxy{vidmemLimit: mib}
	empty.vidmemAfterLoad(nil)
	if empty.vidmemTryCharge(context.Background(), 0, mib) == nil {
		t.Error("charge after restore refused")
	}
}

func TestVidmemConcurrentCharges(t *testing.T) {
	const limit = 64 * mib
	nvp := newVidmemNVP(limit)
	ctx := context.Background()
	var (
		wg      sync.WaitGroup
		mu      sync.Mutex
		charges []*vidmemCharge
	)
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				c := nvp.vidmemTryCharge(ctx, 0, 3*mib/2)
				if c == nil {
					continue
				}
				if !nvp.vidmemSettle(ctx, c, 2*mib, false) {
					nvp.vidmemDecRef(ctx, c)
					continue
				}
				mu.Lock()
				charges = append(charges, c)
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	charged := uint64(len(charges)) * 2 * mib
	if charged == 0 || charged > limit {
		t.Errorf("%d bytes charged, want up to %d", charged, uint64(limit))
	}
	checkUsed(t, nvp, map[uint32]uint64{0: charged})
	for _, c := range charges {
		nvp.vidmemDecRef(ctx, c)
	}
	checkUsed(t, nvp, nil)
}

func TestVidmemHoldRange(t *testing.T) {
	// The hold's page reference is a whole page that no mapping can use.
	if vidmemHoldRange.Length() != uint64(hostarch.PageSize) || vidmemHoldRange.Start%uint64(hostarch.PageSize) != 0 || vidmemHoldRange.Start < math.MaxInt64 {
		t.Errorf("vidmemHoldRange %v", vidmemHoldRange)
	}
}
