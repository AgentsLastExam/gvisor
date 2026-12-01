// Copyright 2023 The gVisor Authors.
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
	"gvisor.dev/gvisor/pkg/context"
	"gvisor.dev/gvisor/pkg/hostarch"
	"gvisor.dev/gvisor/pkg/log"
	"gvisor.dev/gvisor/pkg/safemem"
	"gvisor.dev/gvisor/pkg/sentry/fsutil"
	"gvisor.dev/gvisor/pkg/sentry/memmap"
	"gvisor.dev/gvisor/pkg/sentry/vfs"
	"gvisor.dev/gvisor/pkg/sync"
)

// ConfigureMMap implements vfs.FileDescriptionImpl.ConfigureMMap.
func (fd *uvmFD) ConfigureMMap(ctx context.Context, opts *memmap.MMapOpts) error {
	// UVM_VALIDATE_VA_RANGE, and probably other ioctls, expect that
	// application mmaps of /dev/nvidia-uvm are immediately visible to the
	// driver.
	return vfs.GenericProxyDeviceConfigureMMap(&fd.vfsfd, fd, opts)
}

// Translate implements memmap.Mappable.Translate.
func (fd *uvmFD) Translate(ctx context.Context, required, optional memmap.MappableRange, at hostarch.AccessType) ([]memmap.Translation, error) {
	return []memmap.Translation{
		{
			Source: optional,
			File:   &fd.memmapFile,
			Offset: optional.Start,
			Perms:  hostarch.AnyAccess,
		},
	}, nil
}

// uvmFDMemmapFile implements fsutil.MmapFile by extending
// fsutil.MmapPreciseFile with fallback buffered I/O.
//
// +stateify savable
type uvmFDMemmapFile struct {
	fsutil.MmapPreciseFile

	// nvp and the following fields are used by the GPU memory limit; see
	// vidmem_uvm.go. vidmemOpMu serializes the ioctls that change vidmem,
	// which is protected by nvp.vidmemMu.
	nvp        *nvproxy
	vidmemOpMu sync.Mutex `state:"nosave"`
	vidmem     vidmemUVM

	// vidmemCloseMu serializes MappableRelease and DecRef under a GPU memory
	// limit, and protects the following fields. vidmemClosed is true once the
	// host file is closed. vidmemHeld is the VA space file that this file
	// holds as a UVM MM file, or nil.
	vidmemCloseMu sync.Mutex `state:"nosave"`
	vidmemClosed  bool
	vidmemHeld    *uvmFDMemmapFile
}

// MappableRelease implements fsutil.MmapFile.MappableRelease.
func (mf *uvmFDMemmapFile) MappableRelease() {
	if !mf.vidmemTracked() {
		mf.MmapPreciseFile.MappableRelease()
		return
	}
	mf.vidmemUnref(mf.MmapPreciseFile.MappableRelease)
}

// DecRef implements memmap.File.DecRef.
func (mf *uvmFDMemmapFile) DecRef(fr memmap.FileRange) {
	if !mf.vidmemTracked() {
		mf.MmapPreciseFile.DecRef(fr)
		return
	}
	mf.vidmemUnref(func() { mf.MmapPreciseFile.DecRef(fr) })
}

// MapInternal implements memmap.File.MapInternal.
func (mf *uvmFDMemmapFile) MapInternal(fr memmap.FileRange, at hostarch.AccessType) (safemem.BlockSeq, error) {
	bs, err := mf.MmapPreciseFile.MapInternal(fr, at)
	if err != nil {
		log.Warningf("PERF: uvmFDMemmapFile.MapInternal(%v) failed: %v; falling back to buffered I/O", fr, err)
		return safemem.BlockSeq{}, memmap.BufferedIOFallbackErr{}
	}
	return bs, nil
}
