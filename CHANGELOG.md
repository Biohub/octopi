# Changelog

## [1.8.0](https://github.com/Biohub/octopi/compare/octopi-v1.7.0...octopi-v1.8.0) (2026-12-31)


### ✨ Features

* agent skill and `octopi agents install` for Claude Code, Codex, and other agents ([#81](https://github.com/Biohub/octopi/issues/81)) ([fe4151b](https://github.com/Biohub/octopi/commit/fe4151b171e7d37d3dd1e7e8958e718c668cc572))
* publish the octopi skill and MCP server as a Claude Code and Codex plugin marketplace ([#84](https://github.com/Biohub/octopi/issues/84)) ([92a13f5](https://github.com/Biohub/octopi/commit/92a13f50f03e74455ae3a0a1f2695691a433bf5a))
* run pretrained easymode 3D networks via `--model-weights easymode:<feature>` ([#83](https://github.com/Biohub/octopi/issues/83)) ([13b47b3](https://github.com/Biohub/octopi/commit/13b47b303f0f45da4143f25adfe0cbdceab1fd57))

## [1.7.0](https://github.com/Biohub/octopi/compare/octopi-v1.6.0...octopi-v1.7.0) (2026-09-09)


### ✨ Features

* Huggingface ([#78](https://github.com/Biohub/octopi/issues/78)) ([7ddfbc4](https://github.com/Biohub/octopi/commit/7ddfbc4df8587da4740ed5d35d0b3b6753d80bb3))
* multi-resolution training, sliding-window validation, and URI-based CLI ([#71](https://github.com/Biohub/octopi/issues/71)) ([0e9420c](https://github.com/Biohub/octopi/commit/0e9420c051b6d0372d0929856de8df7b6024503e))


### 🐞 Bug Fixes

* add label override flag for localization ([#75](https://github.com/Biohub/octopi/issues/75)) ([4f39f80](https://github.com/Biohub/octopi/commit/4f39f80be4efec280615d1f748c78823059b36ed))
* center of mass localization ([#76](https://github.com/Biohub/octopi/issues/76)) ([1fb23d7](https://github.com/Biohub/octopi/commit/1fb23d71bd60c456a4adf633f5cffa736748d39f))
* data portal localization pickling issues ([#77](https://github.com/Biohub/octopi/issues/77)) ([7edb379](https://github.com/Biohub/octopi/commit/7edb37972ba3d3333f767fa854b64a9bc44a0fa5))
* handle dict copick_config_path in score-weight lookup ([#72](https://github.com/Biohub/octopi/issues/72)) ([9264d2d](https://github.com/Biohub/octopi/commit/9264d2df1f0f775d249feee94ac8730a2b5a1e91))


### 📝 Documentation

* fix stale CLI/API examples and document URI grammar ([#79](https://github.com/Biohub/octopi/issues/79)) ([41e6582](https://github.com/Biohub/octopi/commit/41e65827b24e14e96b62d9e8e4eb2dbab09fcae2))

## [1.6.0](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.5.0...octopi-v1.6.0) (2026-06-09)


### ✨ Features

* Add MCP server for Claude integration ([#68](https://github.com/chanzuckerberg/octopi/issues/68)) ([d8d57be](https://github.com/chanzuckerberg/octopi/commit/d8d57bede28b7922f97fc59121f11e4122baf8b6))
* New models ([#66](https://github.com/chanzuckerberg/octopi/issues/66)) ([a5d8b06](https://github.com/chanzuckerberg/octopi/commit/a5d8b0632262abe52c7e1c4716522efae6c7c84f))


### 🐞 Bug Fixes

* Improve training and validation efficiency for large tomography datasets ([#64](https://github.com/chanzuckerberg/octopi/issues/64)) ([e3432b3](https://github.com/chanzuckerberg/octopi/commit/e3432b3e806ea9807dc8cc16e751d8b697c437eb))


### 📝 Documentation

* update the docs with more details ([#69](https://github.com/chanzuckerberg/octopi/issues/69)) ([0558808](https://github.com/chanzuckerberg/octopi/commit/0558808379a4cdf602577de9cef5ad2a143b18ea))


### 🧹 Miscellaneous Chores

* remove nnunet workflow from octopi ([#67](https://github.com/chanzuckerberg/octopi/issues/67)) ([f68b3f3](https://github.com/chanzuckerberg/octopi/commit/f68b3f3bcbbaf9bb950114e14f4d8f68f1edc9be))

## [1.5.0](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.4.0...octopi-v1.5.0) (2026-04-13)


### ✨ Features

* Cache dataset, Provide Support for Multi Tomogram Algorithms ([#52](https://github.com/chanzuckerberg/octopi/issues/52)) ([fd4842a](https://github.com/chanzuckerberg/octopi/commit/fd4842a12020653a686c8407eee99c9c18994db9))
* Cropping control ([#54](https://github.com/chanzuckerberg/octopi/issues/54)) ([983d8ee](https://github.com/chanzuckerberg/octopi/commit/983d8ee64b923c11092ae43cf6648c1bdfa1d18c))
* Mdocs2.0 ([#62](https://github.com/chanzuckerberg/octopi/issues/62)) ([78ebe04](https://github.com/chanzuckerberg/octopi/commit/78ebe046e8c4b164768ca8772cf85174ff1e665b))
* Submit Model Exploration jobs on slurm through Submitter ([#58](https://github.com/chanzuckerberg/octopi/issues/58)) ([7f6f96a](https://github.com/chanzuckerberg/octopi/commit/7f6f96a1b64d42da6707987fe7d81c30bf97bfd6))


### 🐞 Bug Fixes

* dashboards description ([#56](https://github.com/chanzuckerberg/octopi/issues/56)) ([56b92a1](https://github.com/chanzuckerberg/octopi/commit/56b92a1f2302e9dce03a3582db8693255ef9fc7c))
* docs page ([#61](https://github.com/chanzuckerberg/octopi/issues/61)) ([ba028ec](https://github.com/chanzuckerberg/octopi/commit/ba028ec23efdcb070d0df67f029e79e9e4128288))
* import error ([#59](https://github.com/chanzuckerberg/octopi/issues/59)) ([52c7043](https://github.com/chanzuckerberg/octopi/commit/52c704369c080f6cfa7b165680143b5bdf89d106))
* import error ([#60](https://github.com/chanzuckerberg/octopi/issues/60)) ([9af258b](https://github.com/chanzuckerberg/octopi/commit/9af258b6eaab3de84babf49aba611fdfbc469fb9))
* improve inference for large volumes ([#57](https://github.com/chanzuckerberg/octopi/issues/57)) ([b4af85d](https://github.com/chanzuckerberg/octopi/commit/b4af85d4c659db76e195cb3f91be28bd5b9fabfa))
* Improve the Documents for training and optuna stability ([#55](https://github.com/chanzuckerberg/octopi/issues/55)) ([3c1c3d0](https://github.com/chanzuckerberg/octopi/commit/3c1c3d00f6ecebef91f7a18ef0aeab2a6ecd2165))
* localize api and save model config at beginning of training ([#63](https://github.com/chanzuckerberg/octopi/issues/63)) ([b6e5727](https://github.com/chanzuckerberg/octopi/commit/b6e57277111508972c8b07cd78c9b2082034b82c))


### 📝 Documentation

* ChimeraX-copick picking tutorial ([#12](https://github.com/chanzuckerberg/octopi/issues/12)) ([824a5ab](https://github.com/chanzuckerberg/octopi/commit/824a5abcc342e80e80fc692ac5942ed97dfa8f8c))

## [1.4.0](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.3.3...octopi-v1.4.0) (2025-12-23)


### ✨ Features

* Download and Import cli ([#51](https://github.com/chanzuckerberg/octopi/issues/51)) ([07861f2](https://github.com/chanzuckerberg/octopi/commit/07861f2ba439acfbeba26b7ef59e5b0728b97fd1))
* lazy-loading and rich-click cli ([#48](https://github.com/chanzuckerberg/octopi/issues/48)) ([dd4d459](https://github.com/chanzuckerberg/octopi/commit/dd4d4597e5283dbfa22b719bab92e7ef9132c41e))


### 🐞 Bug Fixes

* ensure we properly load the model config when fine-tuning the model ([#50](https://github.com/chanzuckerberg/octopi/issues/50)) ([d72f411](https://github.com/chanzuckerberg/octopi/commit/d72f411e1648425aa0c444f6d8b860012236cd4f))

## [1.3.3](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.3.2...octopi-v1.3.3) (2025-11-18)


### 🐞 Bug Fixes

* avoid modifying original objects while iterating ([#46](https://github.com/chanzuckerberg/octopi/issues/46)) ([c1586de](https://github.com/chanzuckerberg/octopi/commit/c1586de2c7f833aea57c74952980ca77686b8bab))

## [1.3.2](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.3.1...octopi-v1.3.2) (2025-11-16)


### 🐞 Bug Fixes

* ensure filtering of picks is correct ([#44](https://github.com/chanzuckerberg/octopi/issues/44)) ([8a70056](https://github.com/chanzuckerberg/octopi/commit/8a700566fba5104b4d16acd98cabced6f07db624))

## [1.3.1](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.3.0...octopi-v1.3.1) (2025-11-15)


### 🐞 Bug Fixes

* keep sw parameter for vcp ([#42](https://github.com/chanzuckerberg/octopi/issues/42)) ([41f5080](https://github.com/chanzuckerberg/octopi/commit/41f50800b32d96abaf1ff64bcaad99c7cb179f15))

## [1.3.0](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.2.0...octopi-v1.3.0) (2025-11-13)


### ✨ Features

* logging ([#26](https://github.com/chanzuckerberg/octopi/issues/26)) ([7ff5e72](https://github.com/chanzuckerberg/octopi/commit/7ff5e723796d8a8ef3fdb46f8f07fa7f527b6a11))
* Optimized inference ([#39](https://github.com/chanzuckerberg/octopi/issues/39)) ([c53a3aa](https://github.com/chanzuckerberg/octopi/commit/c53a3aaf08d5197395d7c6e1fb01bc447c4a9b76))
* remove repeating picks ([#37](https://github.com/chanzuckerberg/octopi/issues/37)) ([aea7d4e](https://github.com/chanzuckerberg/octopi/commit/aea7d4eb2572bce679584cbbab8310de46622163))


### 🐞 Bug Fixes

* allow users to write multiple segmentation targets ([#25](https://github.com/chanzuckerberg/octopi/issues/25)) ([e19509f](https://github.com/chanzuckerberg/octopi/commit/e19509f322f53fde23c8e597ee00b549f7034874))
* beta test feedback ([#27](https://github.com/chanzuckerberg/octopi/issues/27)) ([fab47b8](https://github.com/chanzuckerberg/octopi/commit/fab47b89c31971f246c82ca6d92acd89429bf438))
* minor fixes to writing of new picks and generating segmentation targets ([#24](https://github.com/chanzuckerberg/octopi/issues/24)) ([7a9b7af](https://github.com/chanzuckerberg/octopi/commit/7a9b7af535f620d636319f30428b3edd838f1195))
* nas optimization ([#36](https://github.com/chanzuckerberg/octopi/issues/36)) ([29e18a1](https://github.com/chanzuckerberg/octopi/commit/29e18a15137b6acce899d72f6c8f96fe3a0552d9))
* standard output for log files ([#38](https://github.com/chanzuckerberg/octopi/issues/38)) ([c867efc](https://github.com/chanzuckerberg/octopi/commit/c867efcb46d5f0425fad0136e9d79e9b7d76025b))
* visualization ([#40](https://github.com/chanzuckerberg/octopi/issues/40)) ([812c103](https://github.com/chanzuckerberg/octopi/commit/812c1039bcf9d9cd551592de344adac97f81aa6b))


### 📝 Documentation

* Update README to reflect pip 25.2 updates ([#22](https://github.com/chanzuckerberg/octopi/issues/22)) ([3cd6b4c](https://github.com/chanzuckerberg/octopi/commit/3cd6b4ce1b2145b5c474eee9e3f1fcabb384df3e))

## [1.2.0](https://github.com/chanzuckerberg/octopi/compare/octopi-v1.1.0...octopi-v1.2.0) (2025-08-07)


### ✨ Features

* add release-please configuration for automated releases ([#13](https://github.com/chanzuckerberg/octopi/issues/13)) ([afc2a49](https://github.com/chanzuckerberg/octopi/commit/afc2a49e972c6f2225d01b58712d9bb1da6673db))
* model soup ([#20](https://github.com/chanzuckerberg/octopi/issues/20)) ([81e45c7](https://github.com/chanzuckerberg/octopi/commit/81e45c7b2a3422132d936ad04ba971d8e16eef90))


### 🐞 Bug Fixes

* Add docs extra for docs dependencies. ([#16](https://github.com/chanzuckerberg/octopi/issues/16)) ([14a5b65](https://github.com/chanzuckerberg/octopi/commit/14a5b655050529d5094d3eb2ebd48856ebfe2c34))
* dynamic versioning ([#21](https://github.com/chanzuckerberg/octopi/issues/21)) ([def60ab](https://github.com/chanzuckerberg/octopi/commit/def60ab403b9c8a7b8bd5a51b8f9c079a85b38e1))
* improvements in cli experience and localize command ([52ee7ac](https://github.com/chanzuckerberg/octopi/commit/52ee7ac2f001ffbb096fac320ab9610ca1673855))
* setup automated releases with organization secrets ([#15](https://github.com/chanzuckerberg/octopi/issues/15)) ([a3b04cf](https://github.com/chanzuckerberg/octopi/commit/a3b04cfca8d161953b310b2a18a61995628734ec))


### 🧹 Miscellaneous Chores

* CCIE-4984 conform to open sourcing guidelines ([#19](https://github.com/chanzuckerberg/octopi/issues/19)) ([bd59cde](https://github.com/chanzuckerberg/octopi/commit/bd59cdeee4e85d6bc29e7d4151885e9a9344e508))


### ♻️ Code Refactoring

* Modularize utilities for parsing, I/O, and configuration ([#17](https://github.com/chanzuckerberg/octopi/issues/17)) ([ff54f15](https://github.com/chanzuckerberg/octopi/commit/ff54f1559077a1ef5655fb2d34c7eaf328be2caf))
