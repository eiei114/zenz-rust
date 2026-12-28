# 第三者の著作物

このリポジトリのコードは MIT License ([LICENSE](LICENSE)) です。次のものは別の条件です。

## llama.cpp / ggml (MIT)

推論エンジンは、結果が一致するように [llama.cpp](https://github.com/ggml-org/llama.cpp) と、その派生の
[azooKey/llama.cpp](https://github.com/azooKey/llama.cpp)（`feat/zenz-hc4-gguf` ブランチ）の計算手順を再現しています。

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## zenz-v3.5-xsmall (CC BY-SA 4.0)

モデル [Miwa-Keita/zenz-v3.5-xsmall](https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall) は、このリポジトリに含みません。
利用者が配布元から取得します。ライセンスは [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) です。

## bench/golden.tsv (CC BY-SA 4.0)

`bench/golden.tsv` は MIT License の対象外で、[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) で配布します。

- 読み: 一部は [JMdict](https://www.edrdg.org/wiki/index.php/JMdict-EDICT_Dictionary_Project) から抜き出したもの。
  JMdict は [Electronic Dictionary Research and Development Group](https://www.edrdg.org/) の著作物で、
  同グループの[ライセンス](https://www.edrdg.org/edrdg/licence.html)に従って使っています。
- トークン列と変換結果: 上の zenz-v3.5-xsmall を llama.cpp で動かした出力。
- 変更点: 読みを選んで並べ替え、変換結果を付けた。
