// Copyright 2026 The gVisor Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// This file implements XTables compatibility match dispatcher ("match" extensions)
// for nftables rules via nft-compat. It dispatches to specific match implementations
// like conntrack and addrtype.
//
// Ref: net/netfilter/nft_compat.c

package nftables

import (
	"fmt"

	"gvisor.dev/gvisor/pkg/abi/linux"
	"gvisor.dev/gvisor/pkg/marshal/primitive"
	"gvisor.dev/gvisor/pkg/sentry/socket/netlink/nlmsg"
	"gvisor.dev/gvisor/pkg/syserr"
	"gvisor.dev/gvisor/pkg/tcpip/header"
	"gvisor.dev/gvisor/pkg/tcpip/stack"
)

const (
	tcpudpRevision1   = 1
	tcpudpMaxRevision = tcpudpRevision1
)

// lookupTCPUDPRevision validates if a tcp/udp match revision is supported
// and returns the best revision.
func lookupTCPUDPRevision(name string, rev uint32, family stack.AddressFamily) (uint32, *syserr.AnnotatedError) {
	if family != stack.IP && family != stack.IP6 {
		return 0, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("%s match not supported for family %v", name, family))
	}
	if rev > tcpudpMaxRevision {
		return 0, syserr.NewAnnotatedError(syserr.ErrNotSupported, fmt.Sprintf("%s revision %d not supported", name, rev))
	}
	return tcpudpMaxRevision, nil
}

// lookupCompatMatchRevision validates if a match revision is supported and returns the best revision.
// Ref: net/netfilter/nft_compat.c:nfnl_compat_get_rcu, net/netfilter/x_tables.c:xt_find_revision
func lookupCompatMatchRevision(name string, rev uint32, family stack.AddressFamily) (uint32, *syserr.AnnotatedError) {
	switch name {
	case MatchComment:
		if rev != 0 {
			return 0, syserr.NewAnnotatedError(syserr.ErrProtocolNotSupported, fmt.Sprintf("comment revision %d not supported", rev))
		}
		return 0, nil
	case MatchAddrtype:
		return lookupAddrtypeRevision(rev, family)
	case MatchConntrack:
		return lookupConntrackRevision(rev, family)
	case MatchTCP, MatchUDP:
		return lookupTCPUDPRevision(name, rev, family)
	default:
		return 0, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("match extension %s not supported", name))
	}
}

// compatNoopMatch implements pass-through xtables matches: "comment".
type compatNoopMatch struct {
	// name is the name of the match extension.
	name string
	// revision is the match extension revision.
	revision uint32
	// infoData is the raw netlink attribute payload; saved for dump.
	infoData []byte
}

// comment matches always succeed (net/netfilter/xt_comment.c:comment_mt).
func (op *compatNoopMatch) evaluate(regs *registerSet, evalCtx opEvalCtx) {
	regs.verdict = Verdict{Code: VC(linux.NFT_CONTINUE)}
}

// checkCompatibility implements operation.checkCompatibility.
func (op *compatNoopMatch) checkCompatibility(cCtx *opCompatCtx) *syserr.AnnotatedError {
	return nil
}

// deepCopy implements operation.deepCopy.
func (op *compatNoopMatch) deepCopy() operation {
	opCopy := *op
	opCopy.infoData = append([]byte(nil), op.infoData...)
	return &opCopy
}

// updateReferences implements operation.updateReferences.
func (op *compatNoopMatch) updateReferences(_ *Table, _ *Table, _ operation) {}

// destroy implements operation.destroy.
func (op *compatNoopMatch) destroy() {}

// GetExprName implements operation.GetExprName.
func (op *compatNoopMatch) GetExprName() string {
	return OpTypeMatch.String()
}

// Dump implements operation.Dump.
// Ref: net/netfilter/nft_compat.c:__nft_match_dump()
func (op *compatNoopMatch) Dump() ([]byte, *syserr.AnnotatedError) {
	m := &nlmsg.Message{}
	m.PutAttrString(linux.NFTA_MATCH_NAME, op.name)
	m.PutAttr(linux.NFTA_MATCH_REV, nlmsg.PutU32(op.revision))
	if len(op.infoData) > 0 {
		m.PutAttr(linux.NFTA_MATCH_INFO, primitive.AsByteSlice(op.infoData))
	}
	return m.Buffer(), nil
}

// matchAttrPolicy defines the NLA policy for Match extensions.
// Ref: net/netfilter/nft_compat.c:nft_match_policy
var matchAttrPolicy = []NlaPolicy{
	linux.NFTA_MATCH_NAME: {nlaType: linux.NLA_NUL_STRING},
	linux.NFTA_MATCH_REV:  {nlaType: linux.NLA_BE32, validator: AttrMaxValidator[uint32](255)},
	linux.NFTA_MATCH_INFO: {nlaType: linux.NLA_BINARY},
}

// initMatch parses NFTA_MATCH_* netlink attributes and returns the operation.
// Ref: net/netfilter/nft_compat.c:__nft_match_init()
func initMatch(tab *Table, exprInfo ExprInfo) (operation, *syserr.AnnotatedError) {
	attrs, err := NfParseWithOpts(exprInfo.ExprData, &NfParseOpts{
		Policy: matchAttrPolicy,
	})
	if err != nil {
		return nil, err
	}

	nameAttr, ok := attrs[linux.NFTA_MATCH_NAME]
	if !ok {
		return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, "NFTA_MATCH_NAME attribute is not found")
	}
	name := nameAttr.String()

	rev, ok := AttrNetToHost[uint32](linux.NFTA_MATCH_REV, attrs)
	if !ok {
		return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, "NFTA_MATCH_REV attribute is not found")
	}

	infoAttr, ok := attrs[linux.NFTA_MATCH_INFO]
	if !ok {
		return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, "NFTA_MATCH_INFO attribute is not found")
	}
	infoData := []byte(infoAttr)

	switch name {
	case MatchComment:
		if rev != 0 {
			return nil, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("comment revision %d not supported", rev))
		}
		// nft_match_select_ops and xt_check_match require the complete,
		// aligned xt_comment_info payload, including any bytes after a NUL.
		if len(infoData) != linux.SizeOfXTCommentInfo {
			return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, fmt.Sprintf("comment info size %d, want %d", len(infoData), linux.SizeOfXTCommentInfo))
		}
		return &compatNoopMatch{name: name, revision: rev, infoData: infoData}, nil
	case MatchAddrtype:
		addr, err := parseAddrtypeMatch(tab, rev, infoData)
		if err != nil {
			return nil, err
		}
		return &compatAddrtypeMatch{revision: rev, infoData: infoData, info: *addr}, nil
	case MatchConntrack:
		ct, err := parseConntrackMatch(rev, infoData)
		if err != nil {
			return nil, err
		}
		return &compatCTMatch{revision: rev, infoData: infoData, info: *ct}, nil
	case MatchTCP, MatchUDP:
		if tab.GetAddressFamily() != stack.IP && tab.GetAddressFamily() != stack.IP6 {
			return nil, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("%s match not supported for address family: %v", name, tab.GetAddressFamily()))
		}
		if rev > tcpudpMaxRevision {
			return nil, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("%s revision %d not supported", name, rev))
		}
		return parseTCPUDPMatch(name, rev, infoData)
	default:
		return nil, syserr.NewAnnotatedError(syserr.ErrNoSuchFile, fmt.Sprintf("match extension %s not supported", name))
	}
}

// compatTCPUDPMatch implements the xt_tcp and xt_udp matches, which
// iptables-nft before 1.8.8, such as Ubuntu 22.04's 1.8.7, uses for --sport,
// --dport and --tcp-flags.
// Ref: net/netfilter/xt_tcpudp.c
type compatTCPUDPMatch struct {
	// name is MatchTCP or MatchUDP.
	name string
	// revision is the match extension revision.
	revision uint32
	// infoData is the raw netlink attribute payload; saved for dump.
	infoData []byte
	// info is the match's xt_tcp; an xt_udp sets only its ports and
	// InverseFlags, whose bits for the ports are the same.
	info linux.XTTCP
}

// xtAlign is the size an xtables extension's info takes: XT_ALIGN() in
// include/uapi/linux/netfilter/x_tables.h.
func xtAlign(size int) int {
	return (size + 7) &^ 7
}

// xtInfoFits reports whether an info of length n holds an extension's info of
// size, as Linux takes it: at least size bytes (nft_match_select_ops()), and
// the same once aligned (xt_check_match()).
func xtInfoFits(n, size int) bool {
	return n >= size && xtAlign(n) == xtAlign(size)
}

// parseTCPUDPMatch decodes a tcp or udp match's info.
// Ref: net/netfilter/xt_tcpudp.c:tcp_mt_check(), udp_mt_check() and
// net/netfilter/x_tables.c:xt_check_match()
func parseTCPUDPMatch(name string, rev uint32, infoData []byte) (operation, *syserr.AnnotatedError) {
	op := &compatTCPUDPMatch{name: name, revision: rev, infoData: infoData}
	if name == MatchTCP {
		if !xtInfoFits(len(infoData), linux.SizeOfXTTCP) {
			return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, fmt.Sprintf("tcp info size %d, want %d", len(infoData), linux.SizeOfXTTCP))
		}
		op.info.UnmarshalBytes(infoData[:linux.SizeOfXTTCP])
		if op.info.InverseFlags&^linux.XT_TCP_INV_MASK != 0 {
			return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, fmt.Sprintf("tcp inverse flags %#x unknown", op.info.InverseFlags))
		}
		return op, nil
	}
	if !xtInfoFits(len(infoData), linux.SizeOfXTUDP) {
		return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, fmt.Sprintf("udp info size %d, want %d", len(infoData), linux.SizeOfXTUDP))
	}
	var udp linux.XTUDP
	udp.UnmarshalBytes(infoData[:linux.SizeOfXTUDP])
	if udp.InverseFlags&^linux.XT_UDP_INV_MASK != 0 {
		return nil, syserr.NewAnnotatedError(syserr.ErrInvalidArgument, fmt.Sprintf("udp inverse flags %#x unknown", udp.InverseFlags))
	}
	op.info = linux.XTTCP{
		SourcePortStart:      udp.SourcePortStart,
		SourcePortEnd:        udp.SourcePortEnd,
		DestinationPortStart: udp.DestinationPortStart,
		DestinationPortEnd:   udp.DestinationPortEnd,
		InverseFlags:         udp.InverseFlags,
	}
	return op, nil
}

// portMatch reports whether port is within [start, end], inverted by invert.
// Ref: net/netfilter/xt_tcpudp.c:port_match()
func portMatch(start, end, port uint16, invert bool) bool {
	return (port >= start && port <= end) != invert
}

// match reports whether pkt matches, and whether it must be dropped instead,
// as Linux's matches set hotdrop for a header too short to read.
// Ref: net/netfilter/xt_tcpudp.c:tcp_mt(), udp_mt()
func (op *compatTCPUDPMatch) match(pkt *stack.PacketBuffer) (matched bool, drop bool) {
	protocol, minimum := header.UDPProtocolNumber, header.UDPMinimumSize
	if op.name == MatchTCP {
		protocol, minimum = header.TCPProtocolNumber, header.TCPMinimumSize
	}
	// Linux relies on the rule's own protocol match before this one; a packet
	// of another protocol never matches here.
	switch pkt.NetworkProtocolNumber {
	case header.IPv4ProtocolNumber:
		net := header.IPv4(pkt.NetworkHeader().Slice())
		if len(net) < header.IPv4MinimumSize || net.TransportProtocol() != protocol {
			return false, false
		}
		// A fragment other than the first never matches; a TCP one at offset
		// 8, which could overwrite the first one's flags, is dropped.
		if offset := net.FragmentOffset(); offset != 0 {
			return false, op.name == MatchTCP && offset == 8
		}
	case header.IPv6ProtocolNumber:
		if pkt.TransportProtocolNumber != protocol {
			return false, false
		}
	default:
		return false, false
	}
	transport := pkt.TransportHeader().Slice()
	if len(transport) < minimum {
		return false, true
	}
	info := &op.info
	var source, destination uint16
	if op.name == MatchTCP {
		source, destination = header.TCP(transport).SourcePort(), header.TCP(transport).DestinationPort()
	} else {
		source, destination = header.UDP(transport).SourcePort(), header.UDP(transport).DestinationPort()
	}
	if !portMatch(info.SourcePortStart, info.SourcePortEnd, source, info.InverseFlags&linux.XT_TCP_INV_SRCPT != 0) ||
		!portMatch(info.DestinationPortStart, info.DestinationPortEnd, destination, info.InverseFlags&linux.XT_TCP_INV_DSTPT != 0) {
		return false, false
	}
	if op.name == MatchUDP {
		return true, false
	}
	tcp := header.TCP(transport)
	if (uint8(tcp.Flags())&info.FlagMask == info.FlagCompare) == (info.InverseFlags&linux.XT_TCP_INV_FLAGS != 0) {
		return false, false
	}
	if info.Option == 0 {
		return true, false
	}
	offset := int(tcp.DataOffset())
	if offset < header.TCPMinimumSize {
		return false, true
	}
	if len(transport) < offset {
		return false, true
	}
	return findTCPOption(info.Option, transport[header.TCPMinimumSize:offset], info.InverseFlags&linux.XT_TCP_INV_OPTION != 0), false
}

// findTCPOption reports whether options hold option, inverted by invert.
// Ref: net/netfilter/xt_tcpudp.c:tcp_find_option()
func findTCPOption(option uint8, options []byte, invert bool) bool {
	for i := 0; i < len(options); {
		if options[i] == option {
			return !invert
		}
		if options[i] < 2 || i+1 >= len(options) || options[i+1] == 0 {
			i++
		} else {
			i += int(options[i+1])
		}
	}
	return invert
}

// evaluate implements operation.evaluate.
// Ref: net/netfilter/nft_compat.c:nft_match_eval()
func (op *compatTCPUDPMatch) evaluate(regs *registerSet, evalCtx opEvalCtx) {
	matched, drop := op.match(evalCtx.pkt)
	switch {
	case drop:
		regs.verdict = Verdict{Code: VC(linux.NF_DROP)}
	case matched:
		regs.verdict = Verdict{Code: VC(linux.NFT_CONTINUE)}
	default:
		regs.verdict = Verdict{Code: VC(linux.NFT_BREAK)}
	}
}

// checkCompatibility implements operation.checkCompatibility.
func (op *compatTCPUDPMatch) checkCompatibility(cCtx *opCompatCtx) *syserr.AnnotatedError {
	return nil
}

// deepCopy implements operation.deepCopy.
func (op *compatTCPUDPMatch) deepCopy() operation {
	opCopy := *op
	opCopy.infoData = append([]byte(nil), op.infoData...)
	return &opCopy
}

// updateReferences implements operation.updateReferences.
func (op *compatTCPUDPMatch) updateReferences(_ *Table, _ *Table, _ operation) {}

// destroy implements operation.destroy.
func (op *compatTCPUDPMatch) destroy() {}

// GetExprName implements operation.GetExprName.
func (op *compatTCPUDPMatch) GetExprName() string {
	return OpTypeMatch.String()
}

// Dump implements operation.Dump.
// Ref: net/netfilter/nft_compat.c:__nft_match_dump()
func (op *compatTCPUDPMatch) Dump() ([]byte, *syserr.AnnotatedError) {
	m := &nlmsg.Message{}
	m.PutAttrString(linux.NFTA_MATCH_NAME, op.name)
	m.PutAttr(linux.NFTA_MATCH_REV, nlmsg.PutU32(op.revision))
	m.PutAttr(linux.NFTA_MATCH_INFO, primitive.AsByteSlice(op.infoData))
	return m.Buffer(), nil
}
