// zenz 推論エンジンの C ABI v3。Rust 版と Blood 版が同じものを実装する。
//
// - バッファはすべて呼び出し側が 64 バイト境界・ゼロ初期化で確保する。
//   個数は zenz3_sizes が返す。中身のレイアウトは各実装の自由。
// - q / f / v は zenz3_init 後は読み取り専用。
// - gguf は呼び出し側が mmap したモデルファイル。すべての呼び出しで同じ内容を渡す。
//   engram 表 (f16, 約 32 MB) は 1 トークンに 3 行しか読まないので、q へ写さず gguf から直接読む。
// - scratch は可変。中身は次の呼び出しまで保たれる (KV キャッシュの再利用に使ってよい)。
//   ただし結果が scratch の以前の中身に依存してはならない。
// - 戻り値: 正 = 成功、0 = Blood ランタイムの trap、負 = 入力エラー。
//   Blood の cdylib は trap 時に 0 を返すため、0 を成功に使わない。
//   個数を返す関数は「個数 + 1」を返す。
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// out[0]=q の i8 個数, out[1]=f の f32 個数, out[2]=v の u32 個数, out[3]=scratch の f32 個数。成功 = 1
int32_t zenz3_sizes(const uint8_t *gguf, size_t gguf_len, uint64_t *out, size_t out_len);
// 成功 = 1
int32_t zenz3_init(const uint8_t *gguf, size_t gguf_len, int8_t *q, size_t q_len, float *f, size_t f_len,
                   uint32_t *v, size_t v_len);
// UTF-8 のプロンプト全体 -> トークン ID。個数 + 1
int32_t zenz3_tokenize(const uint8_t *gguf, size_t gguf_len, const uint32_t *v, size_t v_len,
                       const uint8_t *prompt, size_t prompt_len, uint32_t *out, size_t out_len);
// 貪欲生成。EOS (id 3) は含めない。プロンプト + 生成は 256 トークンまで。個数 + 1
int32_t zenz3_generate(const uint8_t *gguf, size_t gguf_len, const int8_t *q, size_t q_len, const float *f,
                       size_t f_len, float *scratch, size_t scratch_len, const uint32_t *prompt,
                       size_t prompt_len, uint32_t max_new, uint32_t *out, size_t out_len);
// トークン ID -> UTF-8 バイト列。バイト数 + 1
int32_t zenz3_detokenize(const uint8_t *gguf, size_t gguf_len, const uint32_t *v, size_t v_len,
                         const uint32_t *ids, size_t ids_len, uint8_t *out, size_t out_len);

#ifdef __cplusplus
}
#endif
