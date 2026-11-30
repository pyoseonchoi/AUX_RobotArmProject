# Revo2 손 조작

프로젝트 루트에서 아래 명령을 실행합니다. 두 연결 방식 모두 BrainCo의 `bc-stark-sdk`를 사용합니다. 이 프로젝트에서 확인한 버전은 2.0.9입니다. 가상환경을 새로 만들 때는 `python -m pip install bc-stark-sdk==2.0.9`로 설치합니다.

### NERO 손목에 연결한 손

```powershell
.\.venv\Scripts\python.exe nero_revo2_touch.py
```

기존 손목 변환 보드를 통해 손의 종류와 6축 위치를 조회합니다. 검지를 한 번 왕복하려면 `--move`를 추가합니다.

### PC의 RS485 포트에 직접 연결한 손

프로젝트 루트의 `revo2_*.py` 스크립트(상태·설정, 모니터링, 촉각, 이동·속도·전류 구동, 잡기, LED·부저·진동)를 쓰세요. 설명은 [docs/effector/REVO2_HAND_KO.md](../../docs/effector/REVO2_HAND_KO.md)에 있습니다. 아래 예제는 BrainCo 예제를 옮긴 원본으로 남겨 두었습니다.

```powershell
.\.venv\Scripts\python.exe examples/revo2/revo2_ctrl.py --port COM5
```

`COM5`를 실제 포트로 바꿉니다. 기본 명령은 장치 정보와 모터 상태를 조회합니다. 같은 포트에 손이 두 개라면 출력에 표시된 주소를 `--id 0x7e`처럼 지정합니다.

| 옵션 | 동작 |
| --- | --- |
| `--touch` | 정전용량식 Revo2 Touch의 다섯 센서를 활성화하고 손가락별 측정값을 한 번 읽습니다. |
| `--positions P1 P2 P3 P4 P5 P6` | 엄지 굽힘, 엄지 보조, 검지, 중지, 약지, 소지 순서로 실제 이동 목표를 전송합니다. 정규화 모드에서 각 값은 0~1000이며 목표 시간은 1.2초입니다. 이후 모터 피드백을 한 번 출력합니다. |

### 공식 코드 출처

BrainCo 커밋 `6c9226c`의 모터 상태 출력과 촉각 센서 설정 코드를 가져왔습니다. 공식 예제의 고정 동작 순서는 사용자가 지정하는 6축 위치 명령으로 바꿨습니다. 장치 검색과 연결 해제는 설치된 SDK의 공통 API를 사용합니다. [모터 예제](https://github.com/BrainCoTech/brainco-hand-sdk/blob/6c9226ca030ae7650b1b27db98407e27eba4d185/python/revo2/revo2_ctrl.py) · [촉각 예제](https://github.com/BrainCoTech/brainco-hand-sdk/blob/6c9226ca030ae7650b1b27db98407e27eba4d185/python/revo2/revo2_touch.py) · [MIT 라이선스](LICENSE)
