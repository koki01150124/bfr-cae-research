"""order_021：比べる 5 手法の符号化と，反転したビット列からの復号．

全ての手法は同じインタフェースを持つ:
    encode(img)                         : 画像 (H,W,3) uint8 → 送る符号（手法ごとの形式）と統計（bpp など）
    receive(code, ber, mask_seed, idx)  : BSC で反転した符号と，反転したビット数を返す
    decode(code)                        : 受信した符号 → (復元画像 (H,W,3) uint8, 復号に失敗したか)

固定長（符号は 0/1 の torch.Tensor (128, h, w)．GPU 上）:
    VPCAE     : ex003 の AE（Theis 構造，seed 0）＋ z ≈ V a（μ なし，D̃ = 128）．位置 (y, x) の a が code[:, y, x]
    BinaryCAE : ex001 の CAE クラス（二値 CAE と BFR-CAE で同じ構造．重みが異なる）
可変長（符号はバイト列．ヘッダは誤りなく届くものとし，データ部だけを反転する）:
    TheisCAE  : 再現実装の CAE（0.01_96，interp_0.02_0.05）．レンジ符号の出力（6 バイトのヘッダの後ろ）を反転．
                復号器（constriction）は，データが確率モデルと矛盾すると例外を出して止まる．本実験では，誤りを検出した
                時点までに復号した係数を用い，それ以降の係数は各チャネルで最も確率の高い値で埋める（robust_decode）．
                誤りを検出した場合を failed とし，検出までに復号できた係数の割合を decoded_frac に記録する
    JPEG      : Pillow（4:2:0，optimized）．数えた bpp が 2 以下の最大の品質．スキャンのエントロピー符号化データを反転

JPEG で復号に失敗した（例外が出た）場合は，画素値 128 の灰色の画像を復元とみなす．
各手法は直前の decode で復号できた符号の割合を last_decoded_frac に持つ（CAE 以外は 1 または 0）．
"""

import io
import json

import constriction
import numpy as np
import torch
from PIL import Image

from channel import fixed_mask, flip_bytes, stream_mask
from ext import PROJECT_ROOT, THEIS_OUT, bl, d3, ec, m1, m3, te, tf, v3

GRAY = 128
CAE_MODEL = (0.01, 96)
CAE_SETTING = "interp_0.02_0.05"
JPEG_TARGET_BPP = 2.0
EX0011 = PROJECT_ROOT / "outputs" / "ex0011_div2k_bfr_cae_div2kval"
BINARY_RUNS = {"binary_cae": EX0011 / "cae" / "lc128_lr0.0001_ber0.1_bs32",
               "bfr_cae": EX0011 / "bfr_cae_fixed" / "lc128_lr0.0001_ber0.1_bs32"}


def gray_like(shape):
    """復号に失敗したときの復元（灰色の画像）．

    Args:
        shape (tuple[int, int]): (H, W)．
    Returns:
        np.ndarray: (H, W, 3) uint8，全て 128．
    """
    return np.full((*shape, 3), GRAY, dtype=np.uint8)


class FixedLengthMethod:
    """固定長の手法の共通部分（符号は (128, h, w) の 0/1）．"""

    fixed = True
    last_decoded_frac = 1.0

    def receive(self, code, ber, mask_seed, idx):
        """符号のビットを反転する．

        Args:
            code (dict): encode の戻り値（"bits": (128,h,w) float 0/1，"size": (H,W)）．
            ber (float): ビット反転確率．
            mask_seed (int): マスクの seed．
            idx (int): 画像の番号．
        Returns:
            tuple[dict, int]: 反転後の符号，反転したビット数．
        """
        mask = fixed_mask(tuple(code["bits"].shape), ber, mask_seed, idx)
        m = torch.from_numpy(mask).to(code["bits"].device, code["bits"].dtype)
        return {**code, "bits": torch.abs(code["bits"] - m)}, int(mask.sum())


class VPCAE(FixedLengthMethod):
    """VP-CAE（先輩の定式化 z ≈ V a，μ なし，D̃ = 128）．"""

    name = "vpcae"

    def __init__(self, ae, P):
        """
        Args:
            ae (torch.nn.Module): ex003 の AE（GPU 上，評価モード）．
            P (dict): V の学習結果（"V": (96, 128)，"mu": 零ベクトル，"tol"）．
        """
        self.ae, self.P = ae, P

    @torch.no_grad()
    def encode(self, img):
        """画像を符号にする（Encoder → BCD）．

        Args:
            img (np.ndarray): (H,W,3) uint8．
        Returns:
            dict: bits (128,h,w)，size (H,W)，latent_shape，bpp．
        """
        x, size = d3.to_tensor(img)
        z = self.ae.encode(x.cuda())
        A, _ = v3.bcd_encode(d3.latent_to_rows(z), self.P)
        h, w = z.shape[2:]
        bits = A.T.reshape(A.shape[1], h, w).contiguous()
        return {"bits": bits, "size": size, "latent_shape": tuple(z.shape), "bpp": bits.numel() / (size[0] * size[1])}

    @torch.no_grad()
    def latent(self, bits):
        """符号 (128, h, w)（または (B, 128, h, w)）から特徴量 V a を作る．

        Args:
            bits (torch.Tensor): (128,h,w) または (B,128,h,w)．
        Returns:
            torch.Tensor: (B, 96, h, w)．
        """
        if bits.dim() == 3:
            bits = bits[None]
        return torch.einsum("dk,bkhw->bdhw", self.P["V"], bits) + self.P["mu"][None, :, None, None]

    @torch.no_grad()
    def decode_float(self, bits):
        """符号から復元画像（丸める前，0〜255）を作る．

        Args:
            bits (torch.Tensor): (B,128,h,w)．
        Returns:
            torch.Tensor: (B,3,8h,8w)．
        """
        return self.ae.decode(self.latent(bits))

    @torch.no_grad()
    def decode(self, code):
        """受信した符号を復号する．

        Args:
            code (dict): receive の戻り値．
        Returns:
            tuple[np.ndarray, bool]: 復元画像 (H,W,3) uint8，失敗したか（常に False）．
        """
        h, w = code["size"]
        return m3.round_image(self.decode_float(code["bits"])[..., :h, :w]), False


class BinaryCAE(FixedLengthMethod):
    """二値 CAE と BFR-CAE（ex0011．構造は同じで重みが異なる）．"""

    def __init__(self, name, seed):
        """
        Args:
            name (str): "binary_cae" または "bfr_cae"．
            seed (int): 学習 seed（0，1，2）．
        """
        self.name, self.seed = name, seed
        self.weight = BINARY_RUNS[name] / str(seed) / "last_checkpoint.pth"
        self.model = m1.load_model(m1.CAE, str(self.weight), seed, latent_channels=128).cuda().eval()

    @torch.no_grad()
    def encode(self, img):
        """画像を二値の潜在にする．

        Args:
            img (np.ndarray): (H,W,3) uint8（H, W は 8 の倍数）．
        Returns:
            dict: bits (128,h,w)，size (H,W)，bpp．
        """
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().cuda() / 255
        _, z_hat = self.model.encode(x)
        size = img.shape[:2]
        return {"bits": z_hat[0], "size": size, "bpp": z_hat.numel() / (size[0] * size[1])}

    @torch.no_grad()
    def decode_float(self, bits):
        """符号から復元画像（丸める前，0〜255）を作る．

        Args:
            bits (torch.Tensor): (B,128,h,w)．
        Returns:
            torch.Tensor: (B,3,8h,8w)．
        """
        return self.model.decode(bits) * 255

    @torch.no_grad()
    def decode(self, code):
        """受信した符号を復号する．

        Args:
            code (dict): receive の戻り値．
        Returns:
            tuple[np.ndarray, bool]: 復元画像 (H,W,3) uint8，失敗したか（常に False）．
        """
        return m3.round_image(self.decode_float(code["bits"][None])), False


class StreamMethod:
    """可変長の手法の共通部分（符号はバイト列．[start, end) のバイトだけを反転する）．"""

    fixed = False

    def receive(self, code, ber, mask_seed, idx):
        """データ部のビットを反転する．

        Args:
            code (dict): encode の戻り値（"data": bytes，"start"，"end"，"size"）．
            ber (float): ビット反転確率．
            mask_seed (int): マスクの seed．
            idx (int): 画像の番号．
        Returns:
            tuple[dict, int]: 反転後の符号，反転したビット数．
        """
        n = (code["end"] - code["start"]) * 8
        mask = stream_mask(n, ber, mask_seed, idx)
        return {**code, "data": flip_bytes(code["data"], code["start"], code["end"], mask)}, int(mask.sum())

    def flip_one(self, code, bit):
        """データ部の 1 ビットだけを反転する．

        Args:
            code (dict): encode の戻り値．
            bit (int): データ部の先頭から数えたビットの位置．
        Returns:
            dict: 反転後の符号．
        """
        mask = np.zeros((code["end"] - code["start"]) * 8, dtype=bool)
        mask[bit] = True
        return {**code, "data": flip_bytes(code["data"], code["start"], code["end"], mask)}


def _decode_channel(decoder, model, n):
    """1 チャネルの記号を復号する．途中で誤りを検出したら，そこまでに復号した記号だけを返す．

    Args:
        decoder (constriction.stream.queue.RangeDecoder): 復号器（この関数の中で状態が進む）．
        model: constriction の確率モデル．
        n (int): 記号の数．
    Returns:
        tuple[np.ndarray, RangeDecoder | None]: 復号できた記号（長さ n 以下），誤りを検出しなければ復号器（検出したら None）．
    """
    backup = decoder.clone()
    try:
        return np.asarray(decoder.decode(model, n)), decoder
    except AssertionError:
        pass
    out = []
    for _ in range(n):  # 先頭の状態に戻り，1 記号ずつ誤りの位置まで復号し直す
        try:
            out.append(int(backup.decode(model)))
        except AssertionError:
            return np.asarray(out, dtype=np.int64), None
    return np.asarray(out, dtype=np.int64), backup


def robust_decode(stream, hist):
    """誤りを含むレンジ符号を復号する．誤りを検出した後の係数は，チャネルごとに最も確率の高い値で埋める．

    ビット列の構成と記号の順序は再現実装の entropy_coding.decode と同じ（チャネル順，その後にエスケープの値）．

    Args:
        stream (bytes): ビット列（ヘッダは正しいものとする）．
        hist (ec.HistogramModel): 確率モデル．
    Returns:
        tuple[np.ndarray, float]: 係数 (K, H/8, W/8) int64，誤りを検出するまでに復号できた記号の割合（1 なら誤り無し）．
    """
    height, width = int.from_bytes(stream[0:2], "little"), int.from_bytes(stream[2:4], "little")
    k_total, n = hist.num_channels, (height // 8) * (width // 8)
    words = np.frombuffer(stream[ec.HEADER_BYTES:], dtype=np.uint32)
    decoder = constriction.stream.queue.RangeDecoder(words)
    z, decoded = np.empty((k_total, n), dtype=np.int64), 0
    for k in range(k_total):
        probs = hist.probs[k]
        mode = int(np.argmax(probs[:-1]))
        idx = np.full(n, mode, dtype=np.int64)
        if decoder is not None:
            part, decoder = _decode_channel(decoder, constriction.stream.model.Categorical(probs, perfect=False), n)
            idx[:len(part)] = part
            decoded += len(part)
        escape = idx == len(probs) - 1
        idx[escape] = mode  # エスケープの値は後で復号する（失敗したら最頻値のまま）
        z[k] = idx + hist.lo[k]
        z[k][escape] = -(1 << 62)  # 目印
    is_escape = z == -(1 << 62)
    n_escape = int(is_escape.sum())
    total = k_total * n + n_escape
    if n_escape:
        rows = np.nonzero(is_escape)[0]
        fill = np.array([hist.lo[r] + int(np.argmax(hist.probs[r][:-1])) for r in rows], dtype=np.int64)
        if decoder is not None:
            part, decoder = _decode_channel(decoder, constriction.stream.model.Uniform(1 << ec.ESCAPE_BITS), n_escape)
            fill[:len(part)] = part.astype(np.int64) - ec.ESCAPE_OFFSET
            decoded += len(part)
        z[is_escape] = fill
    return z.reshape(k_total, height // 8, width // 8), decoded / total


class TheisCAE(StreamMethod):
    """Theis らの CAE の再現実装（エントロピー符号化あり，可変長）．"""

    name = "cae"

    def __init__(self):
        """再現実装の学習済みモデル，λ の設定，確率モデルを読み込む（再現実装のファイルは読み取りのみ）．"""
        alpha, ch = CAE_MODEL
        self.model, self.weight = tf.load_trained(alpha, ch)
        settings = {n: s for n, _, s in te.rate_settings(tf.model_dir(alpha, ch))}
        self.model.log_scales.data = torch.tensor(settings[CAE_SETTING], device="cuda")
        self.kodak_dir = THEIS_OUT / "CAE" / f"{alpha}_{ch}" / "0" / "kodak"
        with open(self.kodak_dir / f"histogram_{CAE_SETTING}.json") as f:
            self.hist = ec.HistogramModel.from_state_dict(json.load(f))

    @torch.no_grad()
    def encode(self, img):
        """画像をビット列にする（再現実装と同じ手順で符号化し直し，保存済みのビット列と一致することを確かめる）．

        Args:
            img (np.ndarray): (H,W,3) uint8．
        Returns:
            dict: data（ビット列全体），start（データ部の先頭），end，size，bpp（データ部＋1 バイト，論文と同じ数え方）．
        """
        h, w = img.shape[:2]
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().cuda()
        z = self.model.encode(x)[0].cpu().numpy().astype(np.int64)
        stream, payload = ec.encode(z, self.hist, h, w, 0, 0)
        return {"data": stream, "start": ec.HEADER_BYTES, "end": len(stream), "size": (h, w),
                "bpp": (payload + 1) * 8 / (h * w)}

    @torch.no_grad()
    def decode(self, code):
        """反転したビット列を同じ確率モデルで復号する（robust_decode）．誤りを検出したら失敗とする．

        Args:
            code (dict): receive の戻り値．
        Returns:
            tuple[np.ndarray, bool]: 復元画像 (H,W,3) uint8，失敗したか．
        """
        z, frac = robust_decode(code["data"], self.hist)
        self.last_decoded_frac = frac
        rec = self.model.decode(torch.from_numpy(z).float()[None].cuda())
        return rec[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy(), frac < 1


def jpeg_scan_range(data):
    """JPEG のスキャンのエントロピー符号化データの範囲 [start, end) を返す（SOS ヘッダの後から EOI の前まで）．

    Args:
        data (bytes): JPEG ファイル．
    Returns:
        tuple[int, int]: (start, end)．
    """
    pos = 2
    while pos < len(data):
        marker = data[pos + 1]
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        if marker == 0xDA:
            return pos + 2 + length, data.rfind(b"\xff\xd9")
        pos += 2 + length
    raise ValueError("SOS が見つからない")


class JPEG(StreamMethod):
    """JPEG（4:2:0，optimized）．数えた bpp（DHT＋スキャンデータ，再現実装と同じ数え方）が 2 以下の最大の品質．"""

    name = "jpeg"

    def encode(self, img):
        """目標 bpp 以下の最大の品質で符号化する．

        Args:
            img (np.ndarray): (H,W,3) uint8．
        Returns:
            dict: data，start，end，size，bpp，quality．
        """
        pixels = img.shape[0] * img.shape[1]
        best = None
        for q in range(1, 101):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=q, subsampling=2, optimize=True)
            data = buf.getvalue()
            bpp = bl.jpeg_counted_bytes(data) * 8 / pixels
            if bpp <= JPEG_TARGET_BPP and (best is None or bpp > best["bpp"]):
                best = {"data": data, "bpp": bpp, "quality": q}
        start, end = jpeg_scan_range(best["data"])
        return {**best, "start": start, "end": end, "size": img.shape[:2]}

    def decode(self, code):
        """反転したファイルを Pillow で復号する．例外が出たら失敗とする．

        Args:
            code (dict): receive の戻り値．
        Returns:
            tuple[np.ndarray, bool]: 復元画像 (H,W,3) uint8，失敗したか．
        """
        try:
            im = Image.open(io.BytesIO(code["data"]))
            im.load()
            rec = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            self.last_decoded_frac = 0.0
            return gray_like(code["size"]), True
        if rec.shape[:2] != tuple(code["size"]):
            self.last_decoded_frac = 0.0
            return gray_like(code["size"]), True
        self.last_decoded_frac = 1.0
        return rec, False
