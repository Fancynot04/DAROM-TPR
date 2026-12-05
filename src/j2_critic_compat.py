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

FORWARD_OBSERVATION_ENTRY_HASHES = {
    "src/envs/episode.py": "86eeaebf0cbe6d3e7bae9a50cff139ad78ad1dd20acf9b3568cdda004cdc2610",
    "src/envs/observation.py": "19b887cb33d05a5130f0721e59542c6a5c8fe73ae567dda9606a596ffa2c02f0",
    "src/j2_c_rewards.py": "9e1264f78934ea3a839b00cceb964ba51fcd64acdd95bad6eb5423c2dc2183f5",
    "src/j2_checkpoint.py": "a1b36b8ebc410c2c5e5b3c7568f915e787f1d2ca76e00646da642df31ba3cab2",
}

PRE_FORWARD_OBSERVATION_ENTRY_HASHES = {
    "src/envs/episode.py": "f7761fdb69b0f08fa3838c9618591eb1de9dcdb9877e97073088de514f111c8f",
    "src/envs/observation.py": "d937745d920b78e99c160f091e928e6c147d484b8dc77d05bd545b9e8e0f225d",
    "src/j2_c_rewards.py": "f47984e1943a348504d6804266fe5bd426f75f315261775a8ffc7bcfa90f56f3",
    "src/j2_checkpoint.py": "6a7eeeff1cbdf2d33cf379b6eb1dcc7ddda19f63207442fee5ed35e25206b64c",
}

PRIORITY_ENTRY_HASHES = {
    "src/envs/episode.py": "2116920a2798024eb962c8d5155efa417d98df4d810f6e330932016776d695e1",
    "src/envs/observation.py": "07fc0c09b3d6427b4beace93f895e7a03454ac521085d6891353e17eafe1b28f",
    "src/j2_c_rewards.py": "b603a7b0d66a64db671c302932c23ef3dba30256e0bad0abe209b9a6cb7139cb",
    "src/j2_checkpoint.py": "8b9ba30fed5f9b5742096fe4f1f63297e71449105744ace0a202fb2018ecf001",
    "src/j2_training.py": "75923e45b60c8f1fa50c2257bc2028b031b1ba7aed26530956124413698e19e7",
}

PRE_PRIORITY_ENTRY_HASHES = {
    "src/envs/episode.py": "86eeaebf0cbe6d3e7bae9a50cff139ad78ad1dd20acf9b3568cdda004cdc2610",
    "src/envs/observation.py": "19b887cb33d05a5130f0721e59542c6a5c8fe73ae567dda9606a596ffa2c02f0",
    "src/j2_c_rewards.py": "9e1264f78934ea3a839b00cceb964ba51fcd64acdd95bad6eb5423c2dc2183f5",
    "src/j2_checkpoint.py": "a1b36b8ebc410c2c5e5b3c7568f915e787f1d2ca76e00646da642df31ba3cab2",
    "src/j2_training.py": "75923e45b60c8f1fa50c2257bc2028b031b1ba7aed26530956124413698e19e7",
}

# C-Hybrid dispatch is opt-in. These reviewed edits preserve the frozen
# continuous update, reward and replay semantics for existing checkpoints.
HYBRID_ENTRY_HASHES = {
    "src/agents/j2_policy.py": "f573c25b06d18417ee708fe42ffa7a7b44d298af273d8dfdfb1656e5ebf9e122",
    "src/agents/j2_sac.py": "53bcd14ddb193380826f6db382444424d9f21e2e8d05f2461b7700dff1204ddb",
    "src/j2_checkpoint.py": "cf9e6649e5560e3ec1f22616e7b79375671906d747fec841c8ca8c4d1aee2dbd",
    "src/j2_training.py": "339db84dd30edf8185c92c85d421a930aa94884bb18f1a01b392d43076be3ab8",
    "src/j2_c_rewards.py": "7a3c003ecd397ff80a1558e7adfe53697274d6a150d5434f040ef644072f7128",
}

PRE_HYBRID_ENTRY_HASHES = {
    "src/agents/j2_policy.py": "36e08ef5530287bea18b6d1fb7946af7916c313b1a6cad39a4f8196566efa69a",
    "src/agents/j2_sac.py": "f0d5db28c1d36a9a9af06d8d9f1a4692dd20ed0590fe1a62ea2168f77b143975",
    **{key: digest for key, digest in PRIORITY_ENTRY_HASHES.items() if not key.startswith("src/envs/")},
}


# C-Hybrid-Native changes add a separate observation and reward contract.
PRE_NATIVE_ENTRY_HASHES = {
    "src/agents/j2_darom_encoder.py": "cc8927fdc80a7f379830e60bca84f83715b57182d62ce0943c73f0c148142ffd",
    "src/agents/j2_policy.py": "f573c25b06d18417ee708fe42ffa7a7b44d298af273d8dfdfb1656e5ebf9e122",
    "src/agents/j2_replay.py": "be08956376b234675eb425ad823665e58e9be2f1b10d2b97ede90f3d9fb10b1e",
    "src/agents/j2_sac.py": "53bcd14ddb193380826f6db382444424d9f21e2e8d05f2461b7700dff1204ddb",
    "src/envs/action_history.py": "eea99ae15200a95948dfa11f0a169129f930ff370c520be6ab8b04a888023660",
    "src/envs/episode.py": "2116920a2798024eb962c8d5155efa417d98df4d810f6e330932016776d695e1",
    "src/envs/j2_driving_samples.py": "247f314d6f003ed007d8698e7e00f1512e2102191fc1c7e7f7ebdc17d9f17be8",
    "src/envs/j2_observation.py": "b8d7d3b613980137345069b4bc60f8fdea5f226add6e794ab452e90c4b5ad00c",
    "src/j2_checkpoint.py": "cf9e6649e5560e3ec1f22616e7b79375671906d747fec841c8ca8c4d1aee2dbd",
    "src/j2_hybrid.py": "b0e3be7424baa989c09cee7dc9a26e1482e7af4bf0d780986e111b851bcc5fbd",
    "src/j2_training.py": "339db84dd30edf8185c92c85d421a930aa94884bb18f1a01b392d43076be3ab8",
}

NATIVE_ENTRY_HASHES = {
    "src/agents/j2_darom_encoder.py": "17fade93a0f5da99d088845ba9e21954c433e11f3a3496c95aa75d43ea7914f9",
    "src/agents/j2_policy.py": "2e6cc501d7ea833fa7b533bd119ab3d15c656c378f2bf5c7f72a4940cc423649",
    "src/agents/j2_replay.py": "efbd8b978d498c2d8c13b6ce17fed42377b1319555e4f4667d6bee375c72010e",
    "src/agents/j2_sac.py": "4cb79d11f0b18ef6c8467dbb466fa87735785864662dcdc45c0069c77c5ba346",
    "src/envs/action_history.py": "206fb75ba6df8a8369eaf850cbca16674d1a97ff6d8fdf90e644498fd4e3843a",
    "src/envs/episode.py": "8ee38ca090d6e6b6f04145487f22624994d8f18bd0aa121bb8af0fcbbc4db100",
    "src/envs/j2_driving_samples.py": "e2c57a562d4fdec40ad7efbca01036340e747048f40e76085da63a1189dc5b7d",
    "src/envs/j2_observation.py": "1cb448002b76d2d82275c44ba819a9665bd4a1f0940ccdef6bf0dcdd35ef19f5",
    "src/j2_checkpoint.py": "824b3490f99f03f5a147a74f8de5793cbdf287df24f046e607f2296d18752589",
    "src/j2_hybrid.py": "9043675b87a050225994818f78b3b3cfe4cfe417556790e8f94b1fec1a36b3f0",
    "src/j2_training.py": "95f086265fee8d3cde29b7278facc7b7fb0e31548db7ea04c0b9d2a8a9056f75",
}

# The decoupled reward retains the reviewed v1 scoring path for old checkpoints.
NATIVE_V1_REWARD_ENTRY_HASHES = {
    "src/j2_checkpoint.py": "824b3490f99f03f5a147a74f8de5793cbdf287df24f046e607f2296d18752589",
    "src/j2_native_hybrid.py": "3a0b0b8de141505fcc81db58578032c9eeb0133e5892151f47ba317ad1905cb4",
    "src/j2_native_rewards.py": "414f0cc428a3ba653dd044e8f322dde06b423970ac570c640a2f05e24ff01232",
    "src/j2_training.py": "95f086265fee8d3cde29b7278facc7b7fb0e31548db7ea04c0b9d2a8a9056f75",
}

NATIVE_V2_REWARD_ENTRY_HASHES = {
    "src/j2_checkpoint.py": "0d7f971e2533a44a959c0cc9d131b63025d6b32205cdf1519c325260d289cbc6",
    "src/j2_native_hybrid.py": "7224a7e295b5f20947c8d464a11e92566b4d1525feedbc02a59c5f2d459b0161",
    "src/j2_native_rewards.py": "d72522eb96f3420a46996362b055c3252eee41ad099d891e6c7f88168306910d",
    "src/j2_training.py": "a058a72ae8246459471e61b108d2416557f4e4f1aae64dd050713201e72ca601",
}
