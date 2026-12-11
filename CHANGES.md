# Изменения относительно апстрима suyash-singh101/fast-dpdfnet

Ветка `gpu-cuda`, коммит 6972a9f.

## 1. GPU: CUDAExecutionProvider (src/fast_dpdfnet/streamer.py)
OnnxRuntime-сессия создается с `providers=["CUDAExecutionProvider","CPUExecutionProvider"]`.
Требуется LD_LIBRARY_PATH: /usr/local/cuda-13/lib64 + cudnn/lib + cu13/lib из venv
(иначе провайдер молча не подхватывается).

## 2. Чанковый потолок запуска в enhance() (src/fast_dpdfnet/streamer.py)
`step_T = min(step_T, 1875)` — один запуск модели на часовых записях деградировал
(упор в память при большом T); чанкование по 64 кадра хуже одного запуска.

## 3. Батчед-экспорт (src/fast_dpdfnet/batched_export.py)
Пакетная обработка/экспорт без изменения семантики.

## Замеры (300-сек отрезок, один и тот же вход)
- CPU: 11.8 с; GPU: 4.1 с — 2.9x.
- Файл 3073 с: CPU 137 с ➡️ GPU 115 с (1.19x) — узкое место рекуррентная часть при большом T.
- Файл 2853 с: GPU ~110 с.

## Прочее
Апстрим-история сохранена как родная (родитель 87b4d58). Бэкапы до правок:
streamer.py.bak-cpu, streamer.py.bak-chunk (в репо не включены).
