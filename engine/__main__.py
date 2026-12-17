import argparse
import math
import os
import sys
import wave

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from v17.release import load_weights, synth


def main():
    parser = argparse.ArgumentParser(description="Chotu-KO V17 · 비상업 연구용 · 24 kHz")
    parser.add_argument("text", help="읽을 한국어 문장")
    parser.add_argument("out", help="저장할 WAV 경로")
    parser.add_argument("--speed", type=float, default=1., help="말하기 속도 배율")
    parser.add_argument("--context", default="", help="직전 대화의 참고 문장. 이 부분은 읽지 않습니다.")
    args = parser.parse_args()
    if not 1 <= len(args.text.strip()) <= 400 or len(args.context)>160:
        parser.error('본문 1~400자, 이전 대화 160자 이내로 입력하세요.')
    if not math.isfinite(args.speed) or not .5 <= args.speed <= 2:
        parser.error("속도는 0.5~2배로 입력하세요.")
    net = load_weights(sys.argv[0])
    y = np.asarray(synth(*net, args.text, args.speed, context=args.context), dtype=np.float32)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("올바른 모노 음성 파형을 생성하지 못했습니다.")
    with open(args.out, "xb") as raw, wave.open(raw, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", "none"))
        f.writeframes(np.rint(y.clip(-1., 1.)*32767).astype("<i2").tobytes())
    print(f"{args.out}  {len(y)/24000:.3f} s  24000 Hz")


if __name__ == "__main__":
    main()
