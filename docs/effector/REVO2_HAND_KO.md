# Revo2 Touch 손 테스트 스크립트

PC의 RS485 포트에 직접 연결한 Revo2 손을 프로젝트 루트에서 시험하는 스크립트 모음입니다. 모두 BrainCo의 `bc-stark-sdk`(이 프로젝트에서 확인한 버전 2.0.9)를 씁니다. Nero 손목(CAN)에 연결한 손은 `nero_revo2_touch.py`를 씁니다.

2026-11-30 확인한 장치: Revo2 Touch(정전용량 촉각), 오른손(MediumRight), SN BCXTR2204J2600022, FW 1.0.22.U, COM8, 주소 0x7F, 460800bps. 상태 한 번 읽기에 약 16ms가 걸립니다.

## 숫자의 뜻

6개짜리 배열은 항상 이 순서입니다.

| 순서 | 이름(`--finger`) | 손가락 |
|---|---|---|
| 1 | `thumb` | 엄지 굽힘 (엄지를 굽히고 펴는 축) |
| 2 | `thumb_aux` | 엄지 보조 (엄지를 손바닥 쪽으로 돌리는 축) |
| 3 | `index` | 검지 |
| 4 | `middle` | 중지 |
| 5 | `ring` | 약지 |
| 6 | `pinky` | 소지 |

| 값 | 범위 | 뜻 |
|---|---|---|
| 위치 | 0~1000 | 0 = 완전히 폄, 1000 = 완전히 굽힘 (정규화 단위 모드) |
| 속도 | -1000~1000 | + 굽힘, - 폄, 0 정지 |
| 전류 | -1000~1000 | + 굽힘 방향 힘, - 펴는 방향 힘 |
| 이동 시간 | 1~2000ms | 목표 위치까지 걸리는 시간 |

촉각 센서는 5개이며 순서는 엄지·검지·중지·약지·소지입니다. 엄지 보조 축에는 센서가 없습니다.

## 스크립트

| 스크립트 | 하는 일 | 손가락이 움직이나 |
|---|---|---|
| `revo2_status.py` | 장치 정보, 6축 위치·속도·전류·상태, 손가락별 한도·보호 전류, 자동 보정, LED·부저·진동, 촉각 센서 켜짐 상태. `--brief`면 현재 상태만 | 아니오 |
| `revo2_monitor.py` | 위치·전류·상태·촉각을 주기적으로 출력하고 `data/revo2/monitor_*.csv`로 저장 | 아니오 |
| `revo2_touch.py` | 촉각 센서를 켜고 손가락별 전체 값 출력, `--watch` 연속, `--calibrate` 영점 보정, `--reset` 재설정 | 아니오 |
| `revo2_indicators.py` | LED 색·모드, LED·부저·진동 켜기/끄기 | 아니오 |
| `revo2_move.py` | 기본은 목표 위치로 이동하고 도착 확인(`--duration-ms` 이동 시간 또는 `--speed` 이동 속도). `--velocity`는 속도 구동, `--current`는 전류 구동(`--seconds` 동안) | 예 |
| `revo2_grip.py` | 네 손가락을 천천히 굽히고, 그 손가락들이 멈춘 뒤 엄지(굽힘 축)를 굽힘(`--thumb-with-fingers`면 동시에). 접촉한 손가락은 그 자리에 멈추고 `--hold`초(기본 2) 유지 후 처음 위치로 다시 폄(`--no-release`면 쥔 채로 끝). 모든 측정값과 판단을 `data/revo2/grip_*.csv`에 기록 | 예 |

| `revo2_shape.py` | grip 기록으로 잡은 물체를 원기둥·구로 추정하고 3D 페이지(`data/revo2/shape_*.html`)를 엶. 손에 연결하지 않음 | 아니오 |

공통 옵션: `--port COM8`(생략하면 모든 포트 검색), 손이 둘이면 `--id 0x7f`. 각 스크립트의 `--help`에 예시가 있습니다.

## 권장 순서

```powershell
.\.venv\Scripts\python.exe revo2_status.py --port COM8
.\.venv\Scripts\python.exe revo2_touch.py --port COM8 --watch          # 손끝을 눌러 보고 Ctrl+C
.\.venv\Scripts\python.exe revo2_monitor.py --port COM8 --seconds 20   # 손끝을 누르며 기록
.\.venv\Scripts\python.exe revo2_move.py --port COM8 --finger index --position 300
.\.venv\Scripts\python.exe revo2_move.py --port COM8 --finger index --position 0 --speed 100
.\.venv\Scripts\python.exe revo2_move.py --port COM8 --finger index --velocity 200 --seconds 1
.\.venv\Scripts\python.exe revo2_move.py --port COM8 --finger index --velocity -200 --seconds 1
.\.venv\Scripts\python.exe revo2_grip.py --port COM8 --fingers index middle --close 600
.\.venv\Scripts\python.exe revo2_indicators.py --port COM8 --led G --led-mode Blink2Hz
```

## 잡은 물체 모양 추정 (revo2_shape.py)

```powershell
.\.venv\Scripts\python.exe revo2_grip.py --port COM8
.\.venv\Scripts\python.exe revo2_shape.py                 # 가장 최근 grip 기록 → 브라우저에 3D
```

- 손의 3D 자세: BrainCo 공식 URDF(`assets/revo2_description`)에 grip 유지 구간의 위치를 관절 각도로 바꿔 넣습니다. 위치 0~1000이 관절 범위(손가락 0~81도, 엄지 굽힘 0~60도, 엄지 회전 0~89도)에 비례한다고 가정합니다. 이 비례 관계는 아직 실측으로 확인하지 않았습니다.
- 맞추기: 접촉한 손가락 겉면에 물체 표면이 닿고, 손의 어떤 점도 물체 안으로 들어가지 않고, 그 손가락을 조금 더 굽히면 물체를 파고드는(=물체 때문에 멈춘) 원기둥과 구를 찾습니다. 손끝 촉각으로 접촉을 알았으면 손끝 패드만 접촉면으로 씁니다.
- 접촉 4~5개만으로는 크기가 하나로 정해지지 않습니다. 2026-11-30 기록 3개는 지름 7~8mm 막대부터 19~30mm 원기둥까지 똑같이 잘 맞았고, 더 크면 엄지가 물체를 파고들었습니다. 그래서 맞는 지름의 범위와 그중 가장 큰 것을 보여 줍니다. 합성 원기둥(반지름 20·25·30mm)에서는 가장 큰 값이 실제보다 0.9~2.9mm 컸습니다.
- 원기둥의 길이(높이)는 알 수 없습니다. 3D 페이지는 손 메시를 GitHub에서 불러오므로 인터넷이 필요하고, 안 되면 점으로 그립니다.

## 안전 처리

- 움직이기 전에 정규화 단위 모드인지, 막힘(Stall) 같은 이상 상태가 없는지 확인합니다.
- `revo2_move.py`는 실패·시간 초과·Ctrl+C이면 움직이던 손가락에 속도 0(정지)을 보냅니다.
- `revo2_move.py`의 속도·전류 구동은 끝 위치(5 이하/995 이상)나 Stall에 닿은 손가락을 바로 멈춥니다. 구동 시간은 최대 5초입니다.
- `revo2_grip.py`는 실패·Ctrl+C이면 정지만 하고 펴지 않습니다(쥔 물체가 떨어지지 않게). `--squeeze-current`로 전류를 걸었더라도 스크립트가 끝날 때는 위치 유지로 바꿉니다.
- 손에 보내는 쓰기 명령은 실패해도 SDK가 오류를 알려 주지 않을 수 있습니다. 정지는 현장에서 눈으로 확인하세요.

## 아직 확인하지 않은 것

- `revo2_grip.py` 접촉 판단 (2026-11-30 grip 기록 3개로 맞춤): 물체에 막히면 펌웨어가 손가락을 스스로 세우고 상태를 Stall이 아닌 Idle로 보고했습니다. 전류는 한 번 읽는 사이에 0 근처로 돌아왔고(정지 직전 최대 267~474), 손끝 촉각은 5~91에 그쳤습니다. 그래서 처음 판단 기준(촉각 +100, 전류 400, Stall)으로는 접촉을 놓쳤고, 손가락이 목표 전에 선 채 8초 시간 한도에 걸려 "실패 또는 중단"이 됐습니다. 지금은 출발 위치에서 움직인 뒤 목표 전에 연속 2번 Idle이면 그 손가락을 한 번 더 밀어 보고, 또 멈추면 접촉으로 봅니다(`--no-recheck`로 끔).
- 접촉 기준값 (22:28까지 grip 기록 전체로 다시 맞춤): 손가락이 막힘 없이 제 속도로 굽는 동안에도 전류가 379까지 올랐고, 한 번은 496이 읽혀(중지, `grip_20261130_222655`) 닿지 않았는데 멈췄습니다. 손끝 촉각도 닿기 전에 67까지 올랐습니다. 그래서 기본값을 전류 600, 촉각 +120으로 올렸습니다. 실제 접촉은 위의 "목표 전 멈춤"으로 잡힙니다.
- 2026-11-30 모니터 기록(`monitor_20261130_214339.csv`)에서 손끝을 눌렀을 때 수직힘은 0에서 가볍게 약 50~60, 세게 400~600, 최대 858~1345까지 올랐습니다. 손가락은 움직이지 않은 기록이라 굽히는 동안의 전류는 아직 모릅니다.
- 촉각 상태 값은 SDK의 해석(Normal 등)과 원래 숫자(0xF200 등)를 함께 출력합니다. 위쪽 바이트는 읽을 때마다 바뀌었고, 그 뜻은 SDK 문서에 없습니다. SDK의 `is_normal()`은 "Normal"인 센서에도 False를 돌려줘서 쓰지 않습니다.
- `revo2_status.py`가 보여 주는 최대 위치(엄지 60, 엄지 보조 89, 나머지 81)와 최대 속도는 펌웨어가 돌려준 값 그대로이며 단위는 SDK 문서에 없습니다(각도일 가능성이 있음).
- LED 읽기값은 Unchanged/Unknown으로 나와 실제 색과 다를 수 있습니다. 부저·진동은 "지금 울려라" 명령이 아니라 알림 기능 스위치이고, 설정이 전원을 껐다 켠 뒤에도 남는지는 확인하지 않았습니다.
- 처음 한 번 장치 검색이 실패한 적이 있어 검색을 최대 3번 시도합니다.
