# Mirror constraints

- Check the declared width at the first convolution, including its materialized
  form. This preserves existing parameter keys and avoids rechecking each layer.
  Only horizontal reflection depends on width.
- Honor an explicit action rule for custom deterministic policies. Keep the
  standard critic invariant even when it shares the actor configuration.
  Custom invariant heads should omit the action rule. No new role flag is needed.
