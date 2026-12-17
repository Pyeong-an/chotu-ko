# Korean V17 voice · CC BY-NC-SA 4.0

**Noncommercial model.** Pyeong-an distributes the Korean voice assets under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/) to the extent of the rights held. See the [legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). The MIT license covers the original software, including the Python files bundled with the model. It does not grant commercial rights to the voice assets.

## Components and attribution

- All numeric model resources under `weights/` in the V17 Python archive, including quantized networks, detector, learned vowel and transition tables, word focus and ending calibration, are distributed on the terms above.
- Source material by **Kyubyong Park**, [KSS Dataset, Korean Single Speaker Speech Dataset](https://www.kaggle.com/datasets/bryanpark/korean-single-speaker-speech-dataset), 2018. Kaggle version 4, transcript v1.4, CC BY-NC-SA 4.0. Recordings come from one professional speaker reading material from Park's books. Source credits include 500 Basic Korean Verbs, 500 Basic Korean Adjectives, Essential Korean Vocabulary and Tuttle Learner's Korean-English Dictionary.
- Pyeong-an filtered, resampled and aligned training examples, extracted acoustic features, trained separate Korean networks, estimated prosody statistics and quantized weights. [HGU-DLLAB's KSS alignment data](https://github.com/HGU-DLLAB/Korean-FastSpeech2-Pytorch#preprocessing) informed noncommercial preprocessing. The original recordings, scripts and alignment files are omitted.
- Architecture reference by KingNish, [Chotu-TTS-v0.3](https://huggingface.co/KingNish/Chotu-TTS-v0.3/tree/1af3810a58e16ab40b0585a3601f8b1fe97d27fd), published under Apache-2.0. This package contains independently developed Korean inference code and local model weights. It contains no upstream ONNX, voice files, source code, diagrams or model card.

## V17 changes

KSS-based additions include a spectral correction network, word-level timing and pitch controls, and a waveform generator fine-tuned to model changes in vowel harmonics. The package contains numeric assets and inference software. No reference audio or third-party synthesizer outputs are bundled.

## Use and redistribution

Credit the creators, link to the license, keep notices and identify changes. Distribute adaptations of the voice assets under the same terms. The license does not supply permission to impersonate a speaker or imply endorsement. Privacy, personality and other rights may require separate review. Do not assume every output is covered by the same rights. Identify synthetic speech where listeners may mistake it for a real recording.

## 한국어 안내

V17의 음성 가중치와 학습한 보정 자료에는 CC BY-NC-SA 4.0을 적용한다. 저작자와 출처를 표시하고 변경 사항을 밝히며, 비영리 목적으로 사용하고 가공한 자료는 동일 조건으로 공유한다. 상업용 제품에 이 모델을 쓰려면 별도 권리 확보가 필요하다. MIT 코드를 사용해 별도로 권리를 확보한 자료로 학습한 모델은 그 자료의 조건을 확인한다. 원 성우나 원저자가 이 프로젝트를 보증하지 않는다.

