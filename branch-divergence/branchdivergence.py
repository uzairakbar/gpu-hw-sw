"""Warp branch divergence detection over SASS (NVIDIA GPU assembly).

A branch diverges when threads of one warp can disagree on its condition.
Conditions that are derived from the thread index are the obvious suspects,
so the pass works in three steps over the control flow graph of a kernel:

  1. walk the CFG depth first from the entry block,
  2. taint every register that is computed from the thread index
     (seeded by the S2R instruction that loads it),
  3. report every integer compare (ISETP) that reads a tainted register.

The pass plugs into the SASS lifter used in class: it only relies on the
block / instruction / operand objects that the lifter's parser produces.
"""

THREAD_ID_LOAD = 'S2R'      # special register -> general purpose register
INT_COMPARE = 'ISETP'       # integer compare, sets the predicate of a branch


def opcode_of(inst):
    '''
    Main opcode of an instruction, skipping the predicate guard if present.
    '''
    if not inst or not inst.opcodes:
        return None
    idx = 1 if inst.pflag else 0
    if idx >= len(inst.opcodes):
        return None
    return inst.opcodes[idx]


def loads_thread_id(inst):
    '''
    True for the S2R instruction that reads the thread index.
    '''
    return (
        opcode_of(inst) == THREAD_ID_LOAD
        and len(inst.operands) > 1
        and inst.operands[1].IsThreadIdx
    )


def dfs(block, stack, visited):
    '''
    dfs on the CFG and put in the stack.
    '''
    if block not in visited:
        visited.add(block)
        stack.append(block)
        for successor in block._succs:
            dfs(successor, stack, visited)


def make_table(stack, def2use, reg2def):
    '''
    Constructs the global reg-to-def and def-to-use tables for registers.
    '''
    for block in stack:
        for inst in block.instructions:
            if not inst or not inst.operands:
                continue

            use_ops, def_op = inst.GetUses(), inst.GetDef()

            # record the writing instruction
            if def_op and def_op.Reg:
                reg2def.setdefault(def_op.Reg, set()).add(inst)

            # record the reading instruction
            for use_op in use_ops:
                if use_op and use_op.Reg in reg2def:
                    for defining_inst in reg2def[use_op.Reg]:
                        def2use.setdefault(defining_inst, set()).add(inst)


def get_thread_dependencies(stack, thread_id_dependent_insts):
    '''
    Identifies instructions that are threadIdx dependent.
    '''
    thread_derived_regs = set()

    # seed: the register the thread ID gets loaded into
    for block in stack:
        for inst in block.instructions:
            if loads_thread_id(inst):
                def_op = inst.GetDef()
                if def_op and def_op.Reg:
                    thread_derived_regs.add(def_op.Reg)
                break

    if not thread_derived_regs:
        return

    # propagate: anything computed from a tainted register is tainted too
    for block in stack:
        for inst in block.instructions:
            if not inst or not inst.operands:
                continue
            if any(use and use.Reg in thread_derived_regs for use in inst.GetUses()):
                def_op = inst.GetDef()
                if def_op and def_op.Reg:
                    thread_derived_regs.add(def_op.Reg)

    # collect: compares that read a tainted register
    for block in stack:
        for inst in block.instructions:
            if not inst or not inst.operands:
                continue
            if opcode_of(inst) != INT_COMPARE:
                continue
            if any(use and use.Reg in thread_derived_regs for use in inst.GetUses()):
                thread_id_dependent_insts.add(inst)


def get_divergent_branches(stack, thread_id_dependent_insts, module):
    '''
    Add only ISETP instructions that directly compare thread ID derived registers
    '''
    s2r, divergent_branches = False, set()

    for block in stack:
        for inst in block.instructions:
            if loads_thread_id(inst):
                s2r = True
                continue

            # only compares that come after the thread ID load count
            if s2r and inst in thread_id_dependent_insts:
                divergent_branches.add(inst.id)

    module.branch_divergence_insts = sorted(divergent_branches)


class BranchDivergence:
    def apply(self, module):
        '''
        Entry point. This is where the magic starts!
        '''
        for func in module.functions:
            blocks = func.blocks
            if not blocks:
                continue

            # the entry block is the first block of the function
            visited, stack = set(), []
            dfs(blocks[0], stack, visited)

            reg2def, def2use = {}, {}
            make_table(stack, def2use, reg2def)

            thread_id_dependent_insts = set()
            get_thread_dependencies(stack, thread_id_dependent_insts)
            get_divergent_branches(stack, thread_id_dependent_insts, module)
