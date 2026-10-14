"""Fetch pinned, licensed simulator functions without executing a notebook."""
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '81cf7d1714bb7b2f5b496407d9055d91dc68dc25'
BASE = f'https://raw.githubusercontent.com/Fraud-Detection-Handbook/fraud-detection-handbook/{COMMIT}/'
NOTEBOOK = 'Chapter_3_GettingStarted/SimulatedDataset.ipynb'
FUNCTIONS = {'generate_customer_profiles_table', 'generate_terminal_profiles_table',
             'get_list_terminals_within_radius', 'generate_transactions_table',
             'generate_dataset', 'add_frauds'}

def main():
    notebook_bytes = urlopen(BASE + NOTEBOOK, timeout=60).read()
    license_bytes = urlopen(BASE + 'LICENSE', timeout=60).read()
    notebook = json.loads(notebook_bytes)
    selected = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if not any(f'def {name}(' in source for name in FUNCTIONS):
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                selected.append(node)
    assert {n.name for n in selected} == FUNCTIONS, 'Expected simulator functions missing'
    # pandas 3 excludes grouping columns from groupby.apply. Iterating complete
    # profile rows preserves CUSTOMER_ID without relying on that older behaviour.
    for node in selected:
        if node.name == 'generate_dataset':
            for i, statement in enumerate(node.body):
                if isinstance(statement, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == 'transactions_df'
                    for t in statement.targets
                ):
                    node.body[i] = ast.parse(
                        "transactions_df = pd.concat([generate_transactions_table(profile, "
                        "start_date=start_date, nb_days=nb_days) for _, profile in "
                        "customer_profiles_table.iterrows()], ignore_index=True)"
                    ).body[0]
                    break
    code = ('# SPDX-License-Identifier: GPL-3.0-only\n'
            '# Derived from Fraud Detection Handbook code; see LICENSE and provenance.json.\n'
            '# Modified 2026-10-14: extracted six functions, replaced groupby.apply\n'
            '# for pandas compatibility, and forwarded the requested start_date.\n'
            'import random\nimport time\nimport numpy as np\nimport pandas as pd\n\n'
            + '\n\n'.join(ast.unparse(n) for n in selected) + '\n')
    folder = ROOT / 'third_party/handbook'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'simulator.py').write_text(code, encoding='utf-8')
    (folder / 'LICENSE').write_bytes(license_bytes)
    # Use the upstream code license for this project, retaining its full text.
    (ROOT / 'LICENSE').write_bytes(license_bytes)
    provenance = {'repository': 'https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook',
                  'commit': COMMIT, 'notebook': NOTEBOOK, 'license': 'GPL-3.0-only',
                  'notebook_sha256': hashlib.sha256(notebook_bytes).hexdigest(),
                  'license_sha256': hashlib.sha256(license_bytes).hexdigest(),
                  'adapted_code_sha256': hashlib.sha256(code.encode()).hexdigest()}
    (folder / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    print('Pinned simulator and license saved; no notebook cells executed.')

if __name__ == '__main__':
    main()
