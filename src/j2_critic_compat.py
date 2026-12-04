"""Reviewed entry-point hashes for exact resume of legacy live-Critic checkpoints."""

CRITIC_MODE_ENTRY_HASHES = {
    "src/agents/j2_policy.py": "14954f668883d9cc0f6eb2bc6d1335ace80180a77605ed1477ec81f9d30b91cc",
    "src/agents/j2_sac.py": "3a1fbbdceb0ed2a676a4aba5b84b7b10d76a6376a733b6c6325efb47289c8179",
    "src/j2_training.py": "6a422a83a51508e43e26c14c12c54fc08f00f69d14865cbb801858db59968843",
    "src/j2_checkpoint.py": "8b5eea015e0f77f66c1072dcb1f50fcd4c0b4dd8dea8722aa22fd6992ca06790",
}

PRE_CONDITIONAL_LEGAL_HASH = "84f04a58cb8f469ced1a2553fc176bd28d3abb39c3b030166a87ef8f440c6c14"
CONDITIONAL_ENTRY_HASHES = {
    "src/agents/j2_policy.py": "36e08ef5530287bea18b6d1fb7946af7916c313b1a6cad39a4f8196566efa69a",
    "src/agents/j2_sac.py": "f0d5db28c1d36a9a9af06d8d9f1a4692dd20ed0590fe1a62ea2168f77b143975",
    "src/j2_training.py": "bda982c6b29df554ef5b1d7d7dbb0347abb6a06c87f3ff4c51590388b0660f4b",
    "src/j2_checkpoint.py": "391703311bfcaf972745aec38d8048e80f6694e25a440bb487d98005007665f3",
    "src/j2_first_legal.py": "1f3fd8f9176a06b76edb222d16185f6d2d10aa213af21e6755df4cc8e1c53df8",
}

PRE_REWARD_PAIR_HASHES = {**CONDITIONAL_ENTRY_HASHES, "src/j2_implicit_reward.py": "ddb346371a3c2b10110a18a4a6a4dd3a3d8a7d6a333abbf31183aa39a395e895"}
REWARD_PAIR_ENTRY_HASHES = {
    "src/j2_training.py": "21ef190d89ef66a277316fbd4077064b3b1eb1ee1d275d708d7899354951dbd5",
    "src/j2_checkpoint.py": "210bc615dba38ef499e892529fe231c9fff5279dcff11ff9dd0c6477c097880f",
    "src/j2_first_legal.py": "0d18790deeaa03e28f09506206c1f433147f043bc08242e77465da53a8d0f64b",
    "src/j2_implicit_reward.py": "6654510ad10004323c91d0f9fc3488b6cf667be6ff54ccb348447425708a8d45",
}

OPPORTUNITY_ENTRY_HASHES = {
    "src/j2_checkpoint.py": "e7aae7826485bf26d34bd3824774cd41f09a30af6ad0cae4a9dbe9c1f821d76b",
    "src/j2_training.py": "fadf3a016ceab890b741af73fa24b8e3ab644bace9efed3e2ca47107b17549b7",
    "src/j2_c_rewards.py": "aeb5ac4e2d644a250c8d011bbea490f3c338757a9df212dc9ad7557964c62572",
}

PRE_OPPORTUNITY_ENTRY_HASHES = {
    "src/j2_checkpoint.py": "210bc615dba38ef499e892529fe231c9fff5279dcff11ff9dd0c6477c097880f",
    "src/j2_training.py": "21ef190d89ef66a277316fbd4077064b3b1eb1ee1d275d708d7899354951dbd5",
    "src/j2_c_rewards.py": "2e655ac26b488d59201a019f3ceaa72569fca99e9ab639a5a1d9aef2f7d38bc6",
}

PREDICTION_ENTRY_HASHES = {
    "src/j2_checkpoint.py": "6a7eeeff1cbdf2d33cf379b6eb1dcc7ddda19f63207442fee5ed35e25206b64c",
    "src/j2_training.py": "75923e45b60c8f1fa50c2257bc2028b031b1ba7aed26530956124413698e19e7",
    "src/j2_c_rewards.py": "f47984e1943a348504d6804266fe5bd426f75f315261775a8ffc7bcfa90f56f3",
}
