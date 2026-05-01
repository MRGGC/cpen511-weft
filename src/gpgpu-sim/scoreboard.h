// Copyright (c) 2009-2011, Tor M. Aamodt, Inderpreet Singh
// The University of British Columbia
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// Redistributions of source code must retain the above copyright notice, this
// list of conditions and the following disclaimer.
// Redistributions in binary form must reproduce the above copyright notice,
// this list of conditions and the following disclaimer in the documentation
// and/or other materials provided with the distribution. Neither the name of
// The University of British Columbia nor the names of its contributors may be
// used to endorse or promote products derived from this software without
// specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include <stdio.h>
#include <stdlib.h>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <array>
#include "assert.h"

#ifndef SCOREBOARD_H_
#define SCOREBOARD_H_

#include "../abstract_hardware_model.h"

class Scoreboard {
 public:
  // mode: 0 = legacy (primary + secondary tables), 1 = mask-aware,
  // 2 = slot-pinned. See scoreboard_redesign_plan.md.
  Scoreboard(unsigned sid, unsigned n_warps, class gpgpu_t *gpu,
             unsigned mode = 0);

  unsigned mode() const { return m_mode; }

  void reserveRegisters(const warp_inst_t *inst);
  void releaseRegisters(const warp_inst_t *inst);
  void releaseRegister(unsigned wid, unsigned regnum);

  bool checkCollision(unsigned wid, const inst_t *inst) const;
  bool pendingWrites(unsigned wid) const;
  void printContents() const;
  const bool islongop(unsigned warp_id, unsigned regnum);

  // Secondary scoreboard for intra-warp co-issue (split-level tracking).
  // Mode 0 (legacy) only — bypassed under modes 1 and 2.
  void reserveRegisterSecondary(unsigned wid, unsigned regnum);
  void releaseRegisterSecondary(unsigned wid, unsigned regnum);
  bool checkCollisionSecondary(unsigned wid, const inst_t *inst) const;
  void clearSecondary(unsigned wid);

  // Mode 1: mask-aware single scoreboard.
  // Each reservation entry tracks (reg, active_mask, ref_count). Hazard
  // checks return true iff any of the inst's read/written regs has an
  // entry whose mask overlaps the candidate's active_mask. See
  // for_claude/docs/scoreboard_redesign_plan.md for design.
  void reserveRegisterMask(unsigned wid, unsigned reg,
                           const active_mask_t &mask);
  void releaseRegisterMask(unsigned wid, unsigned reg,
                           const active_mask_t &mask);
  bool checkCollisionMask(unsigned wid, const inst_t *inst,
                          const active_mask_t &mask) const;
  // Mask-agnostic helper: any in-flight writes for this warp under the
  // active scoreboard table. In mode 1 this checks mask_reg_table; in
  // mode 0 it falls through to legacy reg_table emptiness.
  bool pendingWritesAny(unsigned wid) const;

  // Per-set release dispatcher used at writeback. In mode 0, picks
  // primary vs secondary release based on `is_intra_legacy`. In mode 1,
  // releases (reg, mask) from mask_reg_table; `is_intra_legacy` ignored.
  // In mode 2, releases (reg) from slot_reg_table[wid][slot_id].
  void releaseSetReg(unsigned wid, unsigned reg, const active_mask_t &mask,
                     bool is_intra_legacy, unsigned slot_id = 0);

  // Mode 2: slot-pinned per-half scoreboards. Each warp has two
  // independent scoreboards (one per ibuffer half). Hazard tracking
  // ignores masks since slot ownership guarantees lane-disjoint
  // operation between the two halves. See
  // for_claude/docs/scoreboard_redesign_plan.md.
  static const unsigned NUM_SLOTS = 2;
  void reserveRegisterSlot(unsigned wid, unsigned slot, unsigned regnum);
  void releaseRegisterSlot(unsigned wid, unsigned slot, unsigned regnum);
  bool checkCollisionSlot(unsigned wid, unsigned slot,
                          const inst_t *inst) const;
  bool pendingWritesSlot(unsigned wid, unsigned slot) const {
    return !slot_reg_table[wid][slot].empty();
  }
  bool slotClean(unsigned wid, unsigned slot) const {
    return slot_reg_table[wid][slot].empty();
  }
  bool bothSlotsClean(unsigned wid) const {
    return slot_reg_table[wid][0].empty() && slot_reg_table[wid][1].empty();
  }

 public:
  // Accounting / leak-detection (called from gpu-sim end-of-run dump).
  // Aggregates reserve/release counts, reservation-duration histogram,
  // and any registers still reserved at the end of simulation.
  void dumpAccounting(FILE *out) const;

  // Read-only inspector — dumps the primary and secondary reg sets for one
  // warp. Called from the deadlock-detection path under MEMCO_DBG_DEADLOCK
  // env var. No state mutation.
  void dump_warp_state(FILE *out, unsigned wid) const;

 private:
  void reserveRegister(unsigned wid, unsigned regnum);
  int get_sid() const { return m_sid; }

  unsigned m_sid;
  unsigned m_mode;  // 0=legacy, 1=mask-aware, 2=slot-pinned

  // keeps track of pending writes to registers
  // indexed by warp id, reg_id => pending write count
  std::vector<std::set<unsigned> > reg_table;
  // Register that depend on a long operation (global, local or tex memory)
  std::vector<std::set<unsigned> > longopregs;

  // Secondary path register tracking (for I-Buffer half 1, intra-warp co-issue)
  std::vector<std::set<unsigned> > sec_reg_table;

  // Mode 2: per-warp, per-slot register sets.
  // slot_reg_table[wid][slot][reg] = refcount of pending writes to reg
  // from this slot. Idempotent insert (set semantics) is *wrong* — two
  // consecutive issues from the same slot writing the same reg would
  // collapse to a single entry, and the first retire would erase it
  // before the second retires, losing the second's pending state.
  // Ref-counted map fixes that: each reserve ++, each release --, entry
  // erased when count hits 0.
  std::vector<std::array<std::map<unsigned, unsigned>, NUM_SLOTS> >
      slot_reg_table;

  // Mode 1: per-warp list of mask-aware reservations.
  struct mask_resv {
    unsigned reg;
    active_mask_t mask;
    unsigned ref_count;
    unsigned long long resv_cycle;
  };
  std::vector<std::vector<mask_resv> > mask_reg_table;

  // Mode 1 accounting (used by dumpAccounting + dump_warp_state for leak
  // detection on the deadlock path).
  unsigned long long m_mask_reserve_inserts;       // new entry pushes
  unsigned long long m_mask_reserve_inc_refcount;  // ref_count++ on existing
  unsigned long long m_mask_release_match;          // found and decremented
  unsigned long long m_mask_release_nomatch;        // no matching entry
  unsigned long long m_mask_release_erase;          // ref_count hit 0 + erased

  class gpgpu_t *m_gpu;

  // ---- Accounting (per-shader, scalar; cheap to update) ----
  // primary reg_table activity
  unsigned long long m_primary_reserve_calls;   // reserveRegister insertions
  unsigned long long m_primary_release_calls;   // releaseRegister erases
  // secondary sec_reg_table activity
  unsigned long long m_sec_reserve_calls;
  unsigned long long m_sec_release_calls;
  unsigned long long m_sec_clear_calls;         // clearSecondary invocations
  unsigned long long m_sec_clear_regs_dropped;  // total regs cleared by clearSecondary
  // duration tracking — sum of (release_cycle - reserve_cycle) over all completed reservations
  unsigned long long m_primary_total_duration_cycles;
  unsigned long long m_primary_completed_reservations;
  unsigned long long m_primary_max_duration_cycles;
  unsigned long long m_sec_total_duration_cycles;
  unsigned long long m_sec_completed_reservations;
  unsigned long long m_sec_max_duration_cycles;
  // reservation timestamp lookup: (wid,reg) -> cycle_reserved
  // typedef std::map<std::pair<unsigned,unsigned>, unsigned long long> resv_map_t;
  std::map<std::pair<unsigned, unsigned>, unsigned long long>
      m_primary_resv_cycle;
  std::map<std::pair<unsigned, unsigned>, unsigned long long>
      m_sec_resv_cycle;

 public:
  // Mode 2 (slot-pinned) cross-slot hazard diagnostics. Increments when an
  // issue from one slot would have collided with the *opposite* slot's
  // pending writes — i.e. a hazard the slot-pinned design currently misses.
  // Updated from shader.cc at issue-eligibility check sites.
  // The unmasked variant counts any reg-name overlap (including
  // lane-disjoint cases that aren't real RAWs). The "_real" variant uses
  // a mask-aware shadow table to count only true RAWs.
  unsigned long long m_xslot_primary_issue_would_stall      = 0;
  unsigned long long m_xslot_primary_issue_real_would_stall = 0;
  unsigned long long m_xslot_primary_issue_checks           = 0;
  unsigned long long m_xslot_inter_coissue_would_stall      = 0;
  unsigned long long m_xslot_inter_coissue_real_would_stall = 0;
  unsigned long long m_xslot_inter_coissue_checks           = 0;
  unsigned long long m_xslot_intra_coissue_would_stall      = 0;
  unsigned long long m_xslot_intra_coissue_checks           = 0;

  // Mask-aware shadow table maintained alongside the slot tables (mode 2
  // only) for diagnostic comparison vs sb=1 ground truth. Each reservation
  // pushes (reg, inst's active mask, refcount); each release pops the
  // matching (reg, mask) entry. checkCollisionShadow performs the
  // sb=1-style mask intersection across ALL entries for the warp.
  void reserveShadowMask(unsigned wid, unsigned reg,
                         const active_mask_t &mask);
  void releaseShadowMask(unsigned wid, unsigned reg,
                         const active_mask_t &mask);
  bool checkCollisionShadow(unsigned wid, const class inst_t *inst,
                            const active_mask_t &mask) const;
  // Dump shadow entries that intersect (mask) for any of inst's regs.
  // Used by diag tracing to attribute real_would_stall events.
  void dumpShadowOverlap(unsigned wid, const class inst_t *inst,
                         const active_mask_t &mask, FILE *out,
                         const char *site, unsigned long long cyc) const;

 private:
  std::vector<std::vector<mask_resv> > m_xslot_shadow_mask_table;
 public:
};

#endif /* SCOREBOARD_H_ */
