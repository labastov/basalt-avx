# Basalt 0.7.1 — сервис inference-сервера (Qwen4-35B-A3B-NVFP4) под systemd.
# Юнит: basalt.service (After=nvidia-persistenced, Type=simple — НЕ блокирует загрузку модели ~7 мин;
# до готовности сервер отвечает 503 с Retry-After). Логи: logs/basalt.log, суточное авторотирование
# через /etc/logrotate.d/basalt (daily, rotate 14, compress, copytruncate).
#
# ВАЖНО про VRAM: пока жив контейнер Strata (strata2.28), он держит ~15.7 GiB из 16 GiB карты и
# движок basalt в VRAM не влезет. Останавливай/запускай Strata СВОИМИ руками; `make check` покажет,
# кто сейчас занят GPU. Модель: /DISKS/5TB/AI/models/Qwen4-35B-A3B-NVFP4.basalt (конфиг).

SERVICE          = basalt
UNIT             = /etc/systemd/system/$(SERVICE).service
LOGROTATE_SRC    = $(CURDIR)/basalt.logrotate
UNIT_SRC         = $(CURDIR)/basalt.service
CONFIG           = $(CURDIR)/basalt_config.json
BIN              = $(CURDIR)/bin/basalt
LOG_DIR          = $(CURDIR)/logs
LOG_FILE         = $(LOG_DIR)/basalt.log
API_KEY_FILE     = $(CURDIR)/api_key
MODEL            = /DISKS/5TB/AI/models/Qwen4-35B-A3B-NVFP4.basalt
PORT             = 8383
BASE_URL         = http://127.0.0.1:$(PORT)

.DEFAULT_GOAL = help
.PHONY: help up down stop restart logs fulllogs status test check vram cleanlogs service-install service-uninstall run run-stop run-logs run-status

help: ## Эта справка
	@grep -E '(^[a-zA-Z0-9_-]+:.*?##.*$$)|(^##)' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}{printf "\033[32m%-30s\033[0m %s\n", $$1, $$2}' | sed -e 's/\[32m##/[33m/'

## —— Движок ⚙️ (systemd) ——————————————————————————————————————————————————————

up: ## Поднять сервис (systemctl start; preflight: VRAM свободна, модель на месте)
	@if [ ! -f "$(MODEL)" ]; then echo "НЕТ МОДЕЛИ: $(MODEL) — перенеси .basalt-пак туда (или поправь basalt_config.json)"; exit 1; fi
	@free_mib=$$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); \
	if [ "$$free_mib" -lt 15000 ]; then \
		echo "ВНИМАНИЕ: свободно лишь $$free_mib MiB VRAM — останови Strata (docker stop strata2.28) и повтори make up"; exit 1; fi
	@sudo systemctl start $(SERVICE)
	@echo "started; грузится ~7 мин (19.6 GiB + PLE-таблица в RAM) — следи: make logs, готовность: make status"

down stop: ## Остановить сервис (systemctl stop)
	@sudo systemctl stop $(SERVICE)
	@echo "stopped"

restart: ## Перезапустить сервис
	@sudo systemctl restart $(SERVICE)
	@echo "restarted; готовность: make status"

logs: ## Логи сервера (tail -f; ротация суточная, logrotate)
	@tail -f $(LOG_FILE)

fulllogs: ## Последние 200 строк лога
	@tail -n 200 $(LOG_FILE)

status: ## Жив ли сервис и что отдал /v1/models
	@systemctl is-active $(SERVICE) | sed 's/^/service: /'
	@curl -s -m 5 -H "Authorization: Bearer $$(cat $(API_KEY_FILE))" $(BASE_URL)/v1/models | head -c 400; echo

test: ## Тестовый запрос к работающему серверу (одно предложение, без стриминга)
	@curl -s -m 300 $(BASE_URL)/v1/chat/completions \
		-H "Content-Type: application/json" \
		-H "Authorization: Bearer $$(cat $(API_KEY_FILE))" \
		-d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Скажи одно предложение о себе."}], "max_tokens": 64, "temperature": 0}' \
		| head -c 1000; echo

## —— Локальный запуск из этого дерева (basalt-avx1) 🏠 —————————————————————————
## Для проверки свежесобранного бинарника без деплоя в /SERVICES/basalt и без systemctl.
## ВАЖНО: VRAM одна на всех — перед `make run` останови системный сервис (sudo systemctl stop basalt)
## и/или Strata (docker stop strata2.28); preflight ниже не пустит, пока свободно < 15 GiB.
## Порт 8383 (конфиг этого дерева) — с живым системным сервисом не свяжется.

run: ## Поднять ЛОКАЛЬНЫЙ бинарник этого дерева (nohup; сервис не трогает)
	@if [ ! -f "$(MODEL)" ]; then echo "НЕТ МОДЕЛИ: $(MODEL)"; exit 1; fi
	@free_mib=$$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); \
	if [ "$$free_mib" -lt 15000 ]; then \
		echo "ВНИМАНИЕ: свободно лишь $$free_mib MiB VRAM — останови сервис/Strata (sudo systemctl stop $(SERVICE); docker stop strata2.28) и повтори make run"; exit 1; fi
	@if [ -f $(LOG_DIR)/basalt.pid ] && kill -0 $$(cat $(LOG_DIR)/basalt.pid) 2>/dev/null; then \
		echo "уже работает: pid $$(cat $(LOG_DIR)/basalt.pid) — make run-stop"; exit 1; fi
	@mkdir -p $(LOG_DIR)
	@nohup $(BIN) serve --config $(CONFIG) >> $(LOG_FILE) 2>&1 & echo $$! > $(LOG_DIR)/basalt.pid
	@echo "started pid $$(cat $(LOG_DIR)/basalt.pid); грузится ~6-7 мин — следи: make run-logs, готовность: make run-status"

run-stop: ## Остановить локальный бинарник (по pid из logs/basalt.pid)
	@if [ -f $(LOG_DIR)/basalt.pid ] && kill -0 $$(cat $(LOG_DIR)/basalt.pid) 2>/dev/null; then \
		kill $$(cat $(LOG_DIR)/basalt.pid) && echo "stopped pid $$(cat $(LOG_DIR)/basalt.pid)"; \
	else echo "не работает (pid-файла нет или процесс мёртв)"; fi
	@rm -f $(LOG_DIR)/basalt.pid

run-logs: ## Логи локального запуска (tail -f)
	@tail -f $(LOG_FILE)

run-status: ## Жив ли локальный запуск и что отдал /v1/models
	@if [ -f $(LOG_DIR)/basalt.pid ] && kill -0 $$(cat $(LOG_DIR)/basalt.pid) 2>/dev/null; then \
		echo "local: alive pid $$(cat $(LOG_DIR)/basalt.pid)"; else echo "local: не работает"; fi
	@curl -s -m 5 $(BASE_URL)/v1/models | head -c 400; echo

## —— Отладка 🔍 ————————————————————————————————————————————————————————————————

check: ## Кто занят GPU и память (перед up: Strata должна быть остановлена)
	@echo "— GPU —"; nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
	@nvidia-smi --query-compute-apps=pid,used_memory --format=csv
	@echo "— RAM —"; free -h | head -2
	@echo "— сервис —"; systemctl status $(SERVICE) --no-pager -n 0 2>/dev/null | head -3 || true
	@echo "— контейнеры —"; docker ps --format '{{.Names}}\t{{.Status}}' 2>/dev/null | grep -i strata || echo "(strata-контейнеров нет)"

vram: ## Одна строка: занято/свободно VRAM
	@nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

cleanlogs: ## Обнулить лог (ротацию не трогает)
	@: > $(LOG_FILE) 2>/dev/null || true

## —— Сервис в системе 🔧 ———————————————————————————————————————————————————————

service-install: ## Установить юнит+logrotate в систему и включить автозапуск
	@sudo cp $(UNIT_SRC) $(UNIT)
	@sudo cp $(LOGROTATE_SRC) /etc/logrotate.d/$(SERVICE)
	@sudo systemctl daemon-reload
	@sudo systemctl enable $(SERVICE).service
	@echo "установлен и включён: systemctl status $(SERVICE)"

service-uninstall: ## Выключить автозапуск и убрать юнит/logrotate из системы
	@sudo systemctl disable --now $(SERVICE) 2>/dev/null || true
	@sudo rm -f $(UNIT) /etc/logrotate.d/$(SERVICE)
	@sudo systemctl daemon-reload
	@echo "удалён"
