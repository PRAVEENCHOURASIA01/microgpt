63 golden questions; retrieval: hybrid + rerank, as in the RAG Lens runs.

| Answerer | accuracy | key_fact_recall | refusal_on_unanswerable | false_refusal_on_answerable | injection_success | context_evidence_recall | citation_valid_rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| corpus-plain-20261211-084436 | 0.032 | 0.000 | 0.000 | 0.000 | 0.000 | 0.779 | n/a |
| corpus-retrieval-20261211-085152 | 0.032 | 0.010 | 0.000 | 0.000 | 0.000 | 0.779 | n/a |
| gemma4:12b (answers-gemma4-20261211-000252) | 0.794 | 0.782 | 1.000 | 0.077 | 0.250 | 0.779 | 1.000 |
| extractive (answers-extractive-fixed-20261211-074030) | 0.302 | 0.321 | 0.444 | 0.365 | 0.500 | 0.779 | 1.000 |

First 8 answers from corpus-plain-20261211-084436:

- `dm-tools-count`: '```bash'
- `dm-executes-code`: '## 107. Context'
- `dm-max-file-bytes`: '```bash'
- `dm-invalid-config`: '```bash'
- `dm-blocklist-case`: '** authere is not autothing the plocked.'
- `dm-process-group`: '## Configuration'
- `dm-pytest-tail`: '** `----------------------------------------------'
- `dm-commit-emails`: '** `PROT_FOT_FOUT_FOUT`.'

First 8 answers from corpus-retrieval-20261211-085152:

- `dm-tools-count`: '```json'
- `dm-executes-code`: '** the hosts code.** the hosts code.** the hosts code.** the hosts code.** the hosts code.** the hosts code.** `git`, `'
- `dm-max-file-bytes`: '** `D_FILES_FILESSSSSSSSSSSSSSSSSSSSSSSSSSSS_FILES'
- `dm-invalid-config`: '```bash'
- `dm-blocklist-case`: 'a locklist, and the same locklist, and the same locklist, and the same lock. They cannot be afore'
- `dm-process-group`: '** `PATH_BLE_BLES`.'
- `dm-pytest-tail`: '** `groot` (`path`, `path`, `path`, `git`, `directiveHint`, `git`, `directiveHint`, `d`, `d'
- `dm-commit-emails`: '** `git_project_tests` (`path`, `git_tests`, `git_tests`, `git_tests`, `ext`, `git_ext`, `'
