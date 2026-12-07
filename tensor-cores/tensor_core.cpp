// Compute core / tensor core execution model.
//
// Excerpts: these are the pieces I added to the class simulator (a trimmed
// down MacSim). The simulator itself is not in this repo, so this file does
// not build alone.
//
// Compute instructions no longer finish in the cycle they are issued. They
// sit in a per-core execution buffer until their completion cycle, the
// buffer has a limited width, and a warp cannot issue an instruction that
// reads a register which one of its in-flight instructions still has to write.


// ---------------------------------------------------------------------------
// Instruction classification
// ---------------------------------------------------------------------------

inline bool is_compute(uint8_t opcode) {
  auto it = find(begin(COMPUTE_LIST), end(COMPUTE_LIST), GPU_NVBIT_OPCODE[opcode]);
  return (it != end(COMPUTE_LIST));
}

// Half precision ops (opcode starts with 'H') are the ones that go to the
// tensor core and take tensor_latency cycles. Everything else takes one.
inline int get_latency(uint8_t opcode, int tensor_latency) {
  if (GPU_NVBIT_OPCODE[opcode][0] == 'H')
    return tensor_latency;
  else
    return 1;   // default latency
}


// ---------------------------------------------------------------------------
// Execution buffer
// ---------------------------------------------------------------------------

// Returns true if the buffer is full, in which case the warp has to stall.
bool core_c::add_insts_to_exec_buffer(int completion_cycle, int warp_id, int dest_reg) {
  if (c_exec_buffer.size() >= gpusim->execution_width * c_max_running_warp_num)
    return true;

  ExecutionData instruction_data = {
    warp_id,
    dest_reg,
    completion_cycle
  };
  c_exec_buffer.push_back(instruction_data);

  return false;
}

// Drop everything that has finished by the current cycle.
void core_c::remove_insts_in_exec_buffer(int current_cycle) {
  c_exec_buffer.erase(std::remove_if(
    c_exec_buffer.begin(), c_exec_buffer.end(),
    [current_cycle](const ExecutionData& x) {
        return x.timestamp <= current_cycle;
    }), c_exec_buffer.end());
}

// In the execute stage of the core:
if (is_compute(trace_info->m_opcode)) {

  // if dest regs exist, then get ID else -1
  int dest_reg = trace_info->m_num_dest_regs > 0 ? trace_info->m_dst[0] : -1;
  int completion_cycle = c_cycle + get_latency(trace_info->m_opcode, gpusim->tensor_latency);

  if (add_insts_to_exec_buffer(completion_cycle, c_running_warp->warp_id, dest_reg)) {
    stall_cycles++;
    return;
  }
}


// ---------------------------------------------------------------------------
// Register dependencies
// ---------------------------------------------------------------------------

// True if the next instruction of the running warp reads a register that an
// in-flight instruction of the same warp is going to write.
bool core_c::check_dependency() {
  trace_info_nvbit_small_s* trace_info = c_running_warp->trace_buffer.front();

  // check each source register
  for (int i = 0; i < trace_info->m_num_read_regs; i++) {
    uint16_t src_reg = trace_info->m_src[i];

    // check if it matches with any instructions being executed
    for (const auto& exec_inst : c_exec_buffer) {
      // registers are per warp
      if (exec_inst.warp_id == c_running_warp->warp_id) {
        if (exec_inst.dest_reg == src_reg) {
          return true; // dependency!
        }
      }
    }
  }
  return false; // no dependencies!
}

// Round robin that skips warps which are waiting on one of their own results.
// Returns true if there is nothing to run this cycle.
bool core_c::schedule_warps_rr() {
  if (!c_dispatched_warps.empty()) {
    for (auto w : c_dispatched_warps) {
      if (w->trace_buffer.empty()) {
        // buffer empty => no dependencies!
        auto warp_it = std::find(c_dispatched_warps.begin(), c_dispatched_warps.end(), w);
        c_running_warp = *warp_it;
        c_dispatched_warps.erase(warp_it);
        return false;
      }

      c_running_warp = w;  // tentative warp

      if (!check_dependency()) {
        // no dependencies!
        auto warp_it = std::find(c_dispatched_warps.begin(), c_dispatched_warps.end(), w);
        c_running_warp = *warp_it;
        c_dispatched_warps.erase(warp_it);
        return false;
      }
    }
  }
  c_running_warp = nullptr; // all warps dependent!
  return true;
}
