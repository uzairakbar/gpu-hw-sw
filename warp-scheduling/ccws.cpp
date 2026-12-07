// Cache-Conscious Wavefront Scheduling (CCWS), after Rogers et al., MICRO 2012.
//
// Excerpts: these are the pieces I added to the class simulator (a trimmed
// down MacSim), in the order a memory access goes through them. The
// simulator itself is not in this repo, so this file does not build alone.
//
// Idea: every warp has a small victim tag array (VTA) that remembers the
// lines it recently lost from the L1 cache. A miss that hits in the VTA means
// the warp lost locality to another warp, so its lost-locality score (LLS)
// goes up. Warps are then admitted in order of score until a cumulative
// cutoff is reached, which throttles everybody else.
//
// State added: core_c::VTA_Hits_Total, kept per core so each core tracks its
// own VTA hit count.


// ---------------------------------------------------------------------------
// 1. Eviction: remember the evicted line in the VTA of the warp that owns it.
// ---------------------------------------------------------------------------

// (a) the running warp evicted the line itself (core_c, on an L1 fill)
if (repl_line_addr) {
  Addr repl_ln_tag;
  int set;
  c_l1cache->find_tag_and_set(repl_line_addr, &repl_ln_tag, &set);

  if (c_running_warp->warp_id == wid)
    c_running_warp->ccws_vta_entry->insert(repl_ln_tag);
}

// (b) the fill comes back from memory while the warp is suspended (macsim_c)
if (victim_line_addr) {
  Addr repl_ln_tag;
  int set;
  core_c* core = core_pointers_v[entry->core_id];
  core->c_l1cache->find_tag_and_set(victim_line_addr, &repl_ln_tag, &set);

  auto request_warp = core->c_suspended_warps.find(entry->warp_id);
  if (request_warp != core->c_suspended_warps.end())
    request_warp->second->ccws_vta_entry->insert(repl_ln_tag);
}


// ---------------------------------------------------------------------------
// 2. L1 miss (load or store): probe the VTA and update the score.
// ---------------------------------------------------------------------------

Addr vta_ln_tag;
int set;
c_l1cache->find_tag_and_set(addr, &vta_ln_tag, &set);

bool vta_hit = c_running_warp->ccws_vta_entry->access(vta_ln_tag, true);

if (vta_hit) {
  VTA_Hits_Total += 1;

  // lost locality detected score
  float Cum_LLS_Cutoff = get_running_warp_num() * CCWS_LLS_BASE_SCORE;
  int llds = round((VTA_Hits_Total * CCWS_LLS_K_THROTTLE * Cum_LLS_Cutoff) / (float)inst_count_total);
  if (llds < CCWS_LLS_BASE_SCORE)
    llds = CCWS_LLS_BASE_SCORE;

  c_running_warp->ccws_lls_score = llds;
}


// ---------------------------------------------------------------------------
// 3. Every cycle: scores decay by one point, down to the base score.
//    Applies to the running warp, the dispatched warps and the suspended ones.
// ---------------------------------------------------------------------------

if (c_running_warp) {
  c_running_warp->ccws_lls_score = std::max(
    CCWS_LLS_BASE_SCORE, c_running_warp->ccws_lls_score - 1
  );
}

for (auto w : c_dispatched_warps) {
  w->ccws_lls_score = std::max(
    CCWS_LLS_BASE_SCORE, w->ccws_lls_score - 1
  );
}

for (auto& suspended : c_suspended_warps) {
  suspended.second->ccws_lls_score = std::max(
    CCWS_LLS_BASE_SCORE, suspended.second->ccws_lls_score - 1
  );
}


// ---------------------------------------------------------------------------
// 4. Scheduling: round robin, restricted to the schedulable set.
// ---------------------------------------------------------------------------

// Returns true if there is nothing to run this cycle.
bool core_c::schedule_warps_ccws() {
  int cumulative_lls_cutoff = get_running_warp_num() * CCWS_LLS_BASE_SCORE;

  if (!c_dispatched_warps.empty()) {
    // Copy dispatch queue and sort it by score (descending order)
    std::vector<warp_s*> c_dispatch_warps_sorted(c_dispatched_warps);
    std::sort(
      c_dispatch_warps_sorted.begin(), c_dispatch_warps_sorted.end(),
      [](warp_s* a, warp_s* b) { return a->ccws_lls_score > b->ccws_lls_score; }
    );

    // Admit warps till we hit the cumulative threshold
    std::vector<warp_s*> scheduleable_Warps;
    int cumulative_lls_score = 0;
    for (auto w : c_dispatch_warps_sorted) {
      cumulative_lls_score += w->ccws_lls_score;
      scheduleable_Warps.push_back(w);
      if (cumulative_lls_score > cumulative_lls_cutoff)
        break;
    }

    assert(scheduleable_Warps.size() > 0);   // always at least one schedulable warp

    // Round robin over the dispatch queue, skipping throttled warps
    for (auto w : c_dispatched_warps) {
      if (std::find(scheduleable_Warps.begin(), scheduleable_Warps.end(), w) != scheduleable_Warps.end()) {
        auto warp_it = std::find(c_dispatched_warps.begin(), c_dispatched_warps.end(), w);
        c_running_warp = *warp_it;
        c_dispatched_warps.erase(warp_it);
        return false;
      }
    }
  }

  return true;
}
