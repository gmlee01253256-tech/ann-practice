# LLM 기반 자동 데이터분석 시스템

데이터처리개론 과제 · 2229374 이강민

오픈소스 LLM에게 한국어로 요청하면, LLM이 실행할 프로그램을 JSON으로 고르고 지금까지 만든 프로그램(선형·비선형회귀, 인공신경망)을 실행한 뒤 결과를 설명하는 웹사이트입니다.

## 동작 순서

1. 사용자가 대화창에 요청을 입력 (예: "마력으로 연비 선형회귀랑 비선형회귀 비교해줘")
2. 오픈소스 LLM이 도구 목록을 보고 `{"actions":[{"tool":"regression","args":{"x":"horsepower","y":"mpg","model":"both"}}]}` 형식으로 실행할 프로그램을 결정
3. 브라우저의 JavaScript가 해당 프로그램을 실행하고 표·그래프를 출력
4. 실행 결과 숫자를 다시 LLM에 넘겨 한국어 설명을 생성

## LLM 실행 방식

| 방식 | 설명 |
| --- | --- |
| 브라우저 (WebLLM) | Qwen2.5 1.5B/3B, Llama 3.2 3B 등 오픈소스 모델을 WebGPU로 브라우저 안에서 실행. 서버 불필요. Chrome·Edge 최신 버전 |
| Ollama | 내 컴퓨터의 Ollama 서버(`http://localhost:11434`)에 연결. `OLLAMA_ORIGINS=*` 로 실행 |
| LLM 없이 | 키워드 규칙으로 프로그램 선택 (WebGPU가 없는 기기에서 동작 확인용) |

## 대화로 실행할 수 있는 프로그램

| 도구 | 내용 | 출처 |
| --- | --- | --- |
| `load_example` | 예제 데이터(UCI Auto MPG) 불러오기 | |
| `data_summary` | 열·행 수·기본 통계 | |
| `correlation` | 목표 열과의 상관계수 | |
| `scatter` | 산점도 | |
| `regression` | 경사하강법 선형회귀 / 2차 다항회귀 비교 | 1차 과제 regression-practice |
| `train_ann` | 인공신경망(MLP) 학습, 다중 선형회귀와 비교 | 2차 과제 ann-practice |
| `predict` | 마지막으로 학습한 모델로 새 값 예측 | |

엑셀(.xlsx)·CSV 파일을 올리면 그 데이터로도 분석할 수 있습니다. 모든 계산은 브라우저 안에서 이루어지며 파일과 대화 내용은 외부로 보내지 않습니다.

## 실행

`index.html` 한 파일로 동작합니다. GitHub Pages로 배포하거나 브라우저로 직접 열면 됩니다.
