// Greedy Then Oldest (GTO) warp scheduling.
//
// Excerpt: this is the scheduler I added to the core model of the class
// simulator (a trimmed down MacSim). The simulator itself is not in this repo.
//
// Two bits of state were added for it:
//   core_c::last_scheduled   id of the warp this core ran last
//   warp_s::timestamp        cycle at which the warp was dispatched, set in
//                            the dispatch path with
//                              warp_to_run->trace_info_ptr->timestamp = get_cycle();

// Returns true if there is nothing to run this cycle.
bool core_c::schedule_warps_gto() {

  if (!c_dispatched_warps.empty()) {

    auto greedy_warp = std::find_if(
      c_dispatched_warps.begin(), c_dispatched_warps.end(),
      [&](warp_s* w) { return w->warp_id == last_scheduled; }
    );

    if (greedy_warp != c_dispatched_warps.end()) {
      // Greedy warp: keep running the one we ran last
      c_running_warp = *greedy_warp;
      c_dispatched_warps.erase(greedy_warp);
    }
    else {
      // Oldest warp (lowest timestamp)
      auto oldest_warp = std::min_element(
        c_dispatched_warps.begin(), c_dispatched_warps.end(),
        [](warp_s* a, warp_s* b) { return a->timestamp < b->timestamp; }
      );
      c_running_warp = *oldest_warp;
      c_dispatched_warps.erase(oldest_warp);
    }
    last_scheduled = c_running_warp->warp_id;

    return false;
  }
  return true;
}
