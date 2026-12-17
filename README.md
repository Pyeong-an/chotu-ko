# Chotu KO · Korean streaming TTS

**[설치 없이 한국어 음성 만들기 · Live demo](https://pyeong-an.github.io/chotu-ko/)**

입력한 문장은 브라우저에서 처리합니다. 첫 실행 시 jsDelivr에서 Pyodide와 NumPy 등 실행 환경을, GitHub에서 V17 모델(999,133바이트)을 내려받습니다. 전체 다운로드 용량은 모델보다 큽니다. 데모는 준비된 음성부터 재생하며 합성이 끝나면 문장 전체를 WAV로 저장할 수 있습니다.

**Inspired by [KingNish's Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3).** Independent Korean implementation by Pyeong-an. Unofficial, with no affiliation or endorsement.

[Hugging Face · V17](https://huggingface.co/peace77/chotu-ko)

**[MIT source code](LICENSE) · [Noncommercial Korean V17 model — CC BY-NC-SA 4.0](model/MODEL.md)**

[KingNish의 Chotu TTS](https://huggingface.co/KingNish/Chotu-TTS-v0.3)를 참고해 만든 한국어 단일 화자 음성 합성 실험입니다. CPU에서 한국어 문장을 24 kHz 모노 음성으로 합성합니다. Python과 NumPy가 필요합니다.

| 구성 | 범위 | 이용 조건 |
|---|---|---|
| 원본 코드 | [engine](engine), 비교 도구, 테스트 및 TypeScript 예시 | [MIT](LICENSE) |
| V17 음성 모델 | [실행 파일](model/chotu-ko-v17.pyz) 안의 `weights/` 전체 | [CC BY-NC-SA 4.0](model/MODEL.md) |
| 설계 참고 | KingNish의 영어 Chotu-TTS-v0.3 | [원 프로젝트의 Apache-2.0 표기](https://huggingface.co/KingNish/Chotu-TTS-v0.3) |

**GitHub에 표시되는 MIT는 코드에 적용됩니다.** 실행 파일은 MIT 코드와 별도 조건의 모델을 함께 담고 있습니다. 상업용 앱에 이 음성 모델을 그대로 사용하는 것은 허용하지 않습니다. [모델 출처와 변경 기록](model/MODEL.md)을 먼저 확인하세요.

V17은 어절별 호흡과 높낮이를 조절하고 모음에서 오래 남는 높은 배음을 완화합니다. 반복 모음에는 전자음이 남을 수 있습니다.

## 웹 데모의 가속 및 재생

V17 모델은 그대로 사용합니다. WebAssembly SIMD를 지원하는 환경에서 최대 4개의 워커가 같은 구간의 서로 다른 위상과 잡음 조건을 병렬로 처리합니다. 가속 모듈을 불러올 수 없으면 NumPy로 합성합니다. Web Audio로 재생하며, 합성이 느린 기기에서는 더 오래 버퍼링할 수 있습니다. 재생 시작 시간은 합성 버튼을 누른 뒤 첫 재생을 예약한 시점 기준이며 첫 방문 시의 다운로드와 기기 출력 지연을 제외합니다.

브라우저용 코드와 6,573바이트의 가속 모듈은 999,133바이트 모델 파일과 별도로 전송됩니다. 수치 계산 순서와 활성화 함수 근사로 파형에 미세한 차이가 생길 수 있습니다. 저장 파일에는 전체 음성의 피크를 기준으로 음량 제한이 적용됩니다.

[브라우저 연결 코드](docs/adapter.py.txt)는 저장소 루트에서 `python docs/build.py`로 생성합니다. [SIMD 소스](docs/decoder.c) 첫 줄 근처에 Zig 0.13.0용 빌드 명령이 있습니다. 변경 후에는 [워커](docs/voice.js)의 파일별 캐시 키와 [페이지](docs/index.html)의 워커 캐시 키도 갱신하세요.

## 바로 실행하기

Python 3.12와 NumPy 2.2.6에서 테스트했습니다. 저장소를 내려받고 가상환경을 활성화한 뒤 실행하세요. 신뢰할 수 있는 출처에서 내려받은 파일만 실행하고 [SHA-256](model/SHA256SUMS)을 확인하세요. 출력 파일은 새 이름으로 지정합니다.

```sh
python -m pip install -r requirements.txt
python -I model/chotu-ko-v17.pyz "누나와 나는 금요일 오후에 만나기로 했어요." sample.wav
python -I model/chotu-ko-v17.pyz "내일 오후에 만나요." reply.wav --context "언제 만날까요?" --speed 1
```

이전 대화는 강조와 어조를 정하는 데만 사용합니다. 본문은 1~400자, 이전 대화는 최대 160자입니다. 명령줄 속도는 0.5~2배입니다. 실행 파일은 **999,133바이트**이며 Python, NumPy, 메모리, 비교 화면은 별도입니다.

## 원본과 편집한 코드 비교

```sh
python -I lab.py
```

[로컬 비교 화면](http://127.0.0.1:18779/)에서 예문을 고르거나 직접 입력합니다. ‘두 버전 합성하기’를 누르면 배포 파일과 [편집 가능한 소스](engine/v17/release.py)가 각각 같은 모델로 합성합니다. 기본값으로 먼저 듣고 호흡과 모음 연결을 조정해 보세요. 슬라이더는 미리 듣기에만 적용됩니다. 종료는 Ctrl+C입니다. [안전한 실행 안내](SECURITY.md)

```sh
python -I lab.py check
python -I lab.py build
python -I vectors.py
python -I vectors.py --edit
```

- `check`는 [9개 예문](cases.json)의 원본과 편집본 WAV를 비교하고 빌드합니다. 수정 전에는 모두 `same`이어야 합니다. `changed`는 파형이 바뀌었다는 뜻입니다.
- `build`는 기존 모델과 수정한 Python 코드를 `candidate.pyz`로 묶습니다. 1,000,000바이트를 초과하면 실패합니다.
- `vectors.py`는 파형과 음소 길이, 운율 정보, 블록 크기를 `vectors/original` 또는 `vectors/edit`에 생성합니다. [speech.ts](speech.ts)는 프런트엔드 연결을 위한 인터페이스 예시입니다. iOS와 Android용 실행 엔진은 포함하지 않습니다.

## 설계와 한계

[참고 범위와 연구 결과](RESEARCH.md)에서 원본 구조와 한국어판의 차이를 설명합니다. 문장 단위로 발음과 길이를 계획한 뒤 [chunks](engine/v17/release.py)가 파형을 순차 반환합니다. CLI와 비교 화면은 완성된 WAV를 사용합니다.

‘야외’와 연속 모음이 흐려질 때가 있습니다. 말끝과 강조는 문맥 규칙의 영향을 받으며 서로 다른 대화에도 같은 억양이 나올 수 있습니다. 원음, 전사 자료, 외부 음소 정렬, 학습 체크포인트는 배포하지 않습니다.

