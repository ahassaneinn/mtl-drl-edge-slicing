# ns-3 scenario
`orchestrator.cc` goes to `<ns-3>/scratch/` (setup_vm.sh does this) and is built by `./ns3 build`.
The 5G-LENA part compiles only when `contrib/nr` is present, so the same file also builds in a
tree without nr (then `--net=nr` is refused).

- `PROTOCOL.md`: messages exchanged with the Python agents (v3), the two network models, the
  slice-to-5QI mapping and the port scheme.
- Run it through `edge_slice/run_linux.py` (which builds every command), or by hand, for example:
  ```
  build/scratch/ns3.48-orchestrator-optimized --agent=baseline --net=abstract \
     --rows-file=edge_slice/outputs/replay/replay_test.csv --servers-file=edge_slice/outputs/replay/servers.csv \
     --users-file=edge_slice/outputs/replay/users.csv --out=/tmp/bl --max-rows=2000
  ```
  `--help` lists every option.
