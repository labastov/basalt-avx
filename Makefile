# basalt-avx — build helpers.  The engine itself is started with:
#   bin/basalt serve --config basalt_config.json   (see README.md for the config)

BUILD = build

.DEFAULT_GOAL = help
.PHONY: help configure build test

help: ## This help
	@grep -E '(^[a-zA-Z0-9_-]+:.*?##.*$$)|(^##)' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}{printf "\033[32m%-12s\033[0m %s\n", $$1, $$2}' | sed -e 's/\[32m##/[33m/'

configure: ## Configure the build tree (CMake + Ninja, Release)
	cmake -S . -B $(BUILD) -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all

build: ## Build bin/basalt and friends
	cmake --build $(BUILD)

test: ## The CPU test suite (no GPU needed)
	ctest --test-dir $(BUILD) -L cpu --output-on-failure
