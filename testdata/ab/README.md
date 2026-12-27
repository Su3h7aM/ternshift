# A/B protocol prompts

These eight prompts are generated from files tracked in this repository by
`scripts/ab --regen-prompts`: concatenated `src/**/*.odin`, `docs/*.md`,
`AGENTS.md` and `README.md` as they were then (MIT), truncated to each prompt's byte budget with
local-path patterns filtered out. No third-party fixture text is included.

| File | SHA-256 |
|---|---|
| `prompt-gsq-1024.txt` | `f0977ec46300f957b5de54c8ef59cfb012bdc666a7a44d65872aeed217a20805` |
| `prompt-gsq-2048.txt` | `ea39608849a8533d572750218cc0fafda16b0653f8c913d28f7edccf701f6258` |
| `prompt-gsq-8192.txt` | `5a56c902ad13a8cf74e5210896b0bf5f6976639bc9f9c66f34367b29d8eb75aa` |
| `prompt-gsq-32768.txt` | `b05a51892c0d6737770dd62f602745e924ee95b933cefa8bdc69efbf1a45814c` |
| `prompt-lfm-1024.txt` | `242d3672e6c5afd68aa5a26ad126c6bec0a16ce84c2bd3b4e430925164240465` |
| `prompt-lfm-2048.txt` | `d1bf6c84a706326a10193e103e82870568a479410eafd67b41318f204a346155` |
| `prompt-lfm-8192.txt` | `47efb42058c760779f9485d8ec7ce37904cef01b593cf4de629a821b3aca28bb` |
| `prompt-lfm-32768.txt` | `ac747b3b715c7cbb424f6cc8e6731a21320fa196319cf242ebb03265d42ca672` |
