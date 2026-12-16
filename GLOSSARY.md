# Left-right symmetry in robot policies

A robot's observations, actions, and internal features each have their own rule for left-right reflection.

## Language

**Mirror transformation**:
A left-right reflection that restores the original quantity when applied twice. For example, it exchanges left and right joints and reverses the sign of lateral velocity.

**Mirror equivariance**:
Reflecting the input produces the corresponding **mirror transformation** of the output. For a policy, reflecting the observation produces the mirrored action distribution.

**Mirror invariance**:
The output stays the same under the **mirror transformation** of all relevant inputs. A state value is invariant under state reflection, while an action value is invariant under joint reflection of the state and action.

**Symmetric Equivariant (SE)**:
The term used in SWAP for networks that enforce **mirror equivariance** through their structure.
