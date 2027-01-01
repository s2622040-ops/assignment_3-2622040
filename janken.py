import asyncio
from pathlib import Path
import random
import subprocess
import tempfile
import threading
import time
import wave

import cv2
import flet as ft
import mediapipe as mp
import numpy as np
import simpleaudio

# ジャンケンの手一覧
HANDS = ("グー", "チョキ", "パー")
# 絵文字一覧
HAND_EMOJI = {"グー": "✊", "チョキ": "✌️", "パー": "🖐️"}
# 勝ちのパターン
WIN_PAIRS = {("グー", "チョキ"), ("チョキ", "パー"), ("パー", "グー")}

# 出力するボイスの台本
VOICE_TEXTS = {
    "start": "ジャンケン、ぽん！",
    "draw": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！",
}
# 「ジャンケン、ぽん！」と「あいこでしょ！」で出す猶予を与えるためにスピードを0.77倍にする
VOICE_RATES = {
    "start": 75,
    "draw": 75,
}
# 音声WAVを一時的にリポジトリの外に出しておく
VOICE_DIR = Path(tempfile.gettempdir()) / "janken_voices"
# 画面を表示するカメラ映像の横幅、縦幅
FRAME_W, FRAME_H = 480, 360

# Mac本体の内蔵カメラの番号を調べる(デフォルトでiPhoneのカメラが起動されてしまうため)
def find_builtin_camera_index() -> int:
    # macOSのカメラ検索を試し、Mac以外や取得失敗エラーが起きてもアプリを落とさず無視する
    try:
        import AVFoundation
        # Macにつながっている全ビデオカメラ一覧取得
        devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(
            AVFoundation.AVMediaTypeVideo
        )
        # OpenCV順にカメラIDを並べる
        sorted_devices = sorted(devices, key=lambda d: str(d.uniqueID()))
        # カメラ情報を一台ずつMac内蔵のカメラかどうか確認
        for idx, dev in enumerate(sorted_devices):
            if dev.deviceType() == AVFoundation.AVCaptureDeviceTypeBuiltInWideAngleCamera:
                # Mac内蔵のカメラであれば、番号を返して終了
                return idx
    # エラー時は飛ばす
    except Exception:
        pass
    # 見つからない場合やMac以外の環境の場合はデフォルトの0番を返す
    return 0

# 指定のWAVファイルが使える状態(再生可能)か判定
def _is_valid_wav(wav_path: Path) -> bool:
    # そもそもファイルが存在してない場合はFalseで返す
    if not wav_path.exists():
        return False
    # WAVとして中身を開き、壊れていないか確認、判別
    try:
        with wave.open(str(wav_path), "rb") as wf:
            # 音の長さが0より大きく、16bit形式ならTrueと返す
            return wf.getnframes() > 0 and wf.getsampwidth() == 2
    # ファイル破損、読み込み失敗エラーなどの場合Falseで返す
    except (wave.Error, EOFError, OSError):
        return False

# WAV音声ファイルの作成
def _synthesize_wav(text: str, out_path: Path, rate: int | None = None) -> None:
    # macOSのsayコマンドに渡すオプション一覧組み立て
    base_args = [
        # 速度指定(等倍or一部0.77倍速)
        *(["-r", str(rate)] if rate is not None else []),
        # 出力形式をWAVに指定
        "--file-format=WAVE",
        # 音質を標準的なものに指定
        "--data-format=LEI16@22050",
        # 保存先ファイルパスを指定
        "-o",
        str(out_path),
        # 実際に読み上げさせるテキスト
        text,
    ]
    # 日本語音声のモデル"Kyoko"で作成、Kyokoが入っていない場合は標準音声で作り直す
    try: 
        subprocess.run(["say", "-v", "Kyoko", *base_args], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        subprocess.run(["say", *base_args], check=True)

# 4種類のWAVファイルを保存する一時的なフォルダの作成、辞書にして返す
def prepare_voices() -> dict[str, Path]:
    # 一時的なフォルダの作成
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    # 以下の処理の結果をまとめる辞書
    voices: dict[str, Path] = {}
    # 4つのセリフで未作成なら生成、辞書に登録する
    for key, text in VOICE_TEXTS.items():
        # 音声速度設定
        rate = VOICE_RATES.get(key)
        # 速度指定の有無でファイル名を変える
        filename = f"{key}_r{rate}.wav" if rate is not None else f"{key}.wav"
        # フォルダとファイル名を繋げてフルパスを作成
        wav_path = VOICE_DIR / filename
        # 使えるファイルがまだない時だけ新規作成する
        if not _is_valid_wav(wav_path):
            _synthesize_wav(text, wav_path, rate=rate)
        # 辞書に登録
        voices[key] = wav_path
    # 完成した辞書を返す
    return voices

# WAVファイルを読み込み、音声を再生してから終了まで待機する
def play_wav(wav_path: Path, wait: bool = True) -> None:
    # WAVファイルから再生に必要な情報を取り出す
    with wave.open(str(wav_path), "rb") as wf:
        # モノラル(1)かステレオ(2)かを取得(左右で流れる音声が同じか違うのか)
        channels = wf.getnchannels()
        # 1サンプルのバイト数を取得
        sampwidth = wf.getsampwidth()
        # 1秒あたりのデータ数を取得
        framerate = wf.getframerate()
        # 音の波形データを全て読み込む
        frames = wf.readframes(wf.getnframes())
    # 音データがない場合は無視する
    if not frames:
        return
    # 読み込んだ音声データを再生
    play_obj = simpleaudio.play_buffer(frames, channels, sampwidth, framerate)
    # 待つ設定か確認し、音声終了まで待機
    if wait:
        play_obj.wait_done()

# 1本の指が伸びているか、曲がっているかを、手首からの距離で判定
def is_finger_extended(lm, tip_idx: int, pip_idx: int) -> bool:
    # 手首の座標を取り出す
    wrist = lm[0]
    # 指先の座標を取り出す
    tip = lm[tip_idx]
    # 第二関節の座標を取り出す
    pip = lm[pip_idx]
    # 手首〜指先の距離の2乗を計算
    d_tip = (tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2
    # 手首〜第二関節の距離の2乗を計算
    d_pip = (pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2
    # 指先の方が遠いのか、近いのかの判定結果を返す
    return d_tip > d_pip

# 親指以外(親指は動きや個人差が大きく誤判定しやすいため)の4本から「グー」「チョキ」「パー」「None」を決める
def detect_hand(landmarks) -> str | None:
    # 上から人差し指、中指、薬指、小指が伸びているか判定
    index = is_finger_extended(landmarks, 8, 6)
    middle = is_finger_extended(landmarks, 12, 10)
    ring = is_finger_extended(landmarks, 16, 14)
    pinky = is_finger_extended(landmarks, 20, 18)

    # 伸びている本数を判定
    extended = index + middle + ring + pinky
    # 伸びている本数が0ならグー
    if extended == 0:
        return "グー"
    # 人差し指と中指だけが伸びている場合はチョキ
    if index and middle and not ring and not pinky:
        return "チョキ"
    # 4本全部伸びていれば、パー
    if extended == 4:
        return "パー"
    # それ以外は判定不能
    return None

# 撮影した写真をMediaPipeにかけて、手の形を返す
def recognize_hand_from_photo(frame: np.ndarray, hands) -> str | None:
    # OpenCVのBGR順をMediaPipeのRGB順に変換
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 画像から手を検出
    result = hands.process(rgb)
    # 手が一つも映ってなければNoneを返す
    if not result.multi_hand_landmarks:
        return None
    # 見つかった1つ目の手の21点座標をdetect_handに渡して結果を返す
    return detect_hand(result.multi_hand_landmarks[0].landmark)

# ユーザーの手とPCの手を比べて勝敗orあいこを判定
def judge(user_hand: str, pc_hand: str) -> str:
    # 同じ手ならあいこ
    if user_hand == pc_hand:
        return "draw"
    # 勝ちの組み合わせに含まれていれば勝ち
    if (user_hand, pc_hand) in WIN_PAIRS:
        return "win"
    # それ以外は負け
    return "lose"

# カメラが映る前の一瞬だけ画面に出すダミー画像を作成
def _make_placeholder_jpeg() -> bytes:
    # 真っ黒な画像データ作成
    blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    # JPEG形式に圧縮
    ok, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 75])
    # 成功すればバイト列、失敗した場合は空データを渡す
    return buf.tobytes() if ok else b""

# アプリのウィンドウを作成
def main(page: ft.Page) -> None:
    # ウィンドウ上部のタイトル
    page.title = "カメラじゃんけん"
    # 画面の周囲余白
    page.padding = 20
    # 中身を左右中央揃え
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    # 中身を上から順に並べる
    page.vertical_alignment = ft.MainAxisAlignment.START
    # ウィンドウの初期サイズ
    page.window.width = 600 # 横幅
    page.window.height = 720 # 高さ
    # ウィンドウの最小限のサイズ
    page.window.min_width = 540 # 横幅
    page.window.min_height = 660 # 高さ

    # アプリ全体の状態メモ(起動中、試合中の状態やカメラエラーの内容など)
    state = {"running": True, "playing": False, "camera_error": None}
    # カメラ映像を一旦ロックしておく(追加と取り出しが同時に起きないようにするため)
    frame_lock = threading.Lock()
    # 最新のカメラの1コマを入れておく箱
    latest_frame: list[np.ndarray | None] = [None]
    # MediaPipeでの解析中に終了処理がぶつからないようにする為の鍵
    hands_lock = threading.Lock()
    # MediaPipeの検出器を入れる箱
    hands_holder: list = [None]
    # 準備できた4つの音声ファイルパスを入れる空の辞書
    voices: dict[str, Path] = {}

    # カメラ映像を映す枠
    camera_image = ft.Image(
        # 黒い画像
        src=_make_placeholder_jpeg(),
        # 横幅と縦幅
        width=FRAME_W,
        height=FRAME_H,
        # 縦横比を崩さず、画像全体が端まで切れないようにする
        fit=ft.BoxFit.CONTAIN,
        # チラつき防止
        gapless_playback=True,
        # 角丸
        border_radius=12,
    )
    # カメラ下のガイド文
    mode_text = ft.Text(
        "リアルタイムカメラ表示中（「ぽん！」「しょ！」で撮影します）",
        size=16,
        color=ft.Colors.GREY_700,
    )
    # 自分の出した手(撮影結果)
    user_hand_text = ft.Text("あなた: -", size=22, weight=ft.FontWeight.BOLD)
    # PC側の出した手
    pc_hand_text = ft.Text("PC: -", size=22, weight=ft.FontWeight.BOLD)
    # 中央のメッセージ欄
    status_text = ft.Text(
        "スタートボタンを押してください",
        size=20,
        weight=ft.FontWeight.BOLD,
        color=ft.Colors.BLUE_600,
        text_align=ft.TextAlign.CENTER,
    )

    # 画面への変更を安全に反映させる
    def refresh_ui() -> None:
        # アプリ終了後なら何もしない
        if not state["running"]:
            return
        # 画面を更新、終了直前のタイミングずれでエラーが起きても無視する
        try:
            page.update()
        except Exception:
            pass

    # ウィンドウが閉じられた時に全てのループを止めて、MediaPipeを片付ける
    def stop_app(_=None) -> None:
        # 実行中のフラグをオフにする
        state["running"] = False
        with hands_lock:
            # すでに初期化されていたら解放する
            if hands_holder[0] is not None:
                hands_holder[0].close()
                hands_holder[0] = None

    # 最新のカメラフレームを1枚コピーして返す
    def take_photo() -> np.ndarray | None:
        # 上書きされないようにロックする
        with frame_lock:
            # 映像がなければNone、あれば、独立した1枚にして返す
            return None if latest_frame[0] is None else latest_frame[0].copy()

    # 画像1枚を画質65のJPEGデータに変換して返す
    def _encode_jpeg(frame: np.ndarray) -> bytes | None:
        # JPEG圧縮
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
        # 成功したらバイト列、失敗したらNone
        return buf.tobytes() if ok else None

    # 撮った写真1枚をMediaPipeで解析し出した手を返す
    def _analyze_photo(photo: np.ndarray) -> str | None:
        # 終了処理とぶつからないように鍵をかける
        with hands_lock:
            # すでにアプリ終了中ならすぐ抜ける
            if not state["running"]:
                return None
            # 最初の1回目の撮影時だけMediaPipe検出器を初期化する
            if hands_holder[0] is None:
                hands_holder[0] = mp.solutions.hands.Hands(
                    # 静止画1枚モード
                    static_image_mode=True,
                    # 軽量モデル
                    model_complexity=0,
                    # 最大1手
                    max_num_hands=1,
                    # 信頼度
                    min_detection_confidence=0.5,
                )
            # 写真1枚を解析して結果を返す
            return recognize_hand_from_photo(photo, hands_holder[0])

    # 内蔵カメラを開き、アプリが閉じるまで最新映像を撮り続ける
    def capture_loop() -> None:
        # 内蔵カメラ番号を取得
        cam_idx = find_builtin_camera_index()
        # 該当番号のカメラをmacOSのAVFoundation経由で開く
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
        # 内蔵カメラ番号で開けなかった予備として0番を試す
        if not cap.isOpened() and cam_idx != 0:
            cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        # 開けなかったらエラーメッセージを書き残して終了する
        if not cap.isOpened():
            state["camera_error"] = (
                "カメラを開けませんでした。\n"
                "システム設定 > プライバシーとセキュリティ > カメラ を確認してください。"
            )
            return

        # カメラから受け取る元映像を軽めの640x480に抑える
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # アプリ終了まで0.03秒ごとに最新映像を鏡反転・縮小して終了時にカメラを閉じる
        try:
            # アプリ起動時繰り返し
            while state["running"]:
                # カメラから1コマ呼び出す
                ret, frame = cap.read()
                # 読み込み失敗なら少し時間空けて次のコマへやり直す
                if not ret:
                    time.sleep(0.03)
                    continue

                # 映像を左右反転(鏡映し)
                frame = cv2.flip(frame, 1)
                # 表示サイズを480x360に縮小
                frame = cv2.resize(frame, (FRAME_W, FRAME_H))
                # ロックしてから、最新フレームを上書き保存
                with frame_lock:
                    latest_frame[0] = frame
                time.sleep(0.03)
        # どのような結果でもカメラを解放する
        finally:
            cap.release()

    # 0.06秒ごとに最新映像を画面へ流し続ける(リアルタイム表示)
    async def preview_loop() -> None:
        while state["running"]:
            err = state["camera_error"]
            # カメラからエラーが届いたら、画面に表示する
            if err:
                status_text.value = err
                status_text.color = ft.Colors.RED_700
                refresh_ui()
                return
            # 最新の1コマを取得
            frame = take_photo()
            # フレームがあれば裏でJPEG圧縮、アプリ起動中なら貼り替えて画面更新
            if frame is not None:
                # 裏でJPEG圧縮
                jpg_bytes = await asyncio.to_thread(_encode_jpeg, frame)
                # 圧縮成功&起動中なら画像を差し替え
                if jpg_bytes is not None and state["running"]:
                    camera_image.src = jpg_bytes
                    refresh_ui()
            await asyncio.sleep(0.06)

    # ジャンケン全体の流れ制御
    async def game_loop() -> None:
        # 試合本体を実行、途中で想定外エラーが出ても赤字で表示、ボタンが再び押せるように戻す
        try:
            # 初回スタート時にWAVを生成
            if not voices:
                status_text.value = "音声を準備しています..."
                status_text.color = ft.Colors.GREY_700
                refresh_ui()
                voices.update(await asyncio.to_thread(prepare_voices))
            # 1回目に流す音声「ジャンケン、ぽん！」をセット
            voice_key = "start"
            # 勝敗が決まるまで繰り返し
            while state["running"]:
                # ガイド文の表示
                status_text.value = VOICE_TEXTS[voice_key]
                status_text.color = ft.Colors.BLUE_600
                pc_hand_text.value = "PC: 🤔 ..."
                mode_text.value = (
                    "リアルタイムカメラ表示中（「ぽん！」「しょ！」で撮影します）"
                )
                refresh_ui()

                # カメラ表示を止めずに音声を再生
                await asyncio.to_thread(play_wav, voices[voice_key], True)
                # 音声中にウィンドウが閉じられたらループを抜ける
                if not state["running"]:
                    break
                # 「ぽん！」「しょ！」が終わった瞬間に写真を1枚撮影
                photo = take_photo()
                # 写真があればMediaPipeで出した手を解析をする
                user_hand = (
                    await asyncio.to_thread(_analyze_photo, photo)
                    if photo is not None
                    else None
                )
                # 解析中に閉じられたらループを抜ける
                if not state["running"]:
                    break

                # PC側の手をランダムに決める
                pc_hand = random.choice(HANDS)
                # 手が映ってない、判別不可能などの場合無効として試合を終了させる
                if user_hand is None:
                    mode_text.value = "📸 撮影結果: なし"
                    user_hand_text.value = "あなた: なし"
                    pc_hand_text.value = f"PC: {HAND_EMOJI[pc_hand]} {pc_hand}"
                    status_text.value = "何も出しませんでした！（無効）"
                    status_text.color = ft.Colors.ORANGE_700
                    refresh_ui()
                    break

                # 勝敗判定
                outcome = judge(user_hand, pc_hand)
                # 撮影結果
                mode_text.value = f"📸 撮影結果: {HAND_EMOJI[user_hand]} {user_hand}"
                # ユーザーの手
                user_hand_text.value = f"あなた: {HAND_EMOJI[user_hand]} {user_hand}"
                # PCの手
                pc_hand_text.value = f"PC: {HAND_EMOJI[pc_hand]} {pc_hand}"
                # あいこの場合
                if outcome == "draw":
                    # 表示テキスト
                    status_text.value = "あいこ！もう一回！"
                    # 色
                    status_text.color = ft.Colors.ORANGE_700
                    refresh_ui()
                    # 次までの猶予
                    await asyncio.sleep(2.0)
                    # 次の音声を「あいこでしょ！」に変える
                    voice_key = "draw"
                    continue

                # 勝ちの場合
                if outcome == "win":
                    # 表示テキスト
                    status_text.value = "🎉 あなたの勝ち！"
                    # 色
                    status_text.color = ft.Colors.GREEN_700
                # 負けの場合
                else:
                    # 表示テキスト
                    status_text.value = "😢 あなたの負け！"
                    # 色
                    status_text.color = ft.Colors.RED_700
                refresh_ui()

                # 勝ちor負けの音声が終わるまで待つ
                await asyncio.to_thread(play_wav, voices[outcome], True)
                # 勝敗がついたら終了
                break
        # エラーが起きたら内容を赤字で画面に表示
        except Exception as exc:
            status_text.value = f"エラーが発生しました: {exc}"
            status_text.color = ft.Colors.RED_700
            refresh_ui()
        # どのような終わりでも必ず実行する
        finally:
            # 試合中のフラグをオフ
            state["playing"] = False
            # ボタンを有効化
            start_button.disabled = False
            # ボタンの文字を変更
            start_button.content = "もう一回あそぶ"
            refresh_ui()

    # スタートボタンが押された時に起動する
    def on_start_click(_: ft.ControlEvent) -> None:
        # ボタンクリックを受け取る、すでに試合中なら無視する
        if state["playing"]:
            return
        # 試合中フラグをオン
        state["playing"] = True
        # 試合中の連打を防ぐためボタンを無効化
        start_button.disabled = True
        # 「あなた/PC」の手を"-"にリセットする
        user_hand_text.value = "あなた: -"
        pc_hand_text.value = "PC: -"
        refresh_ui()
        # イベントループ上でジャンケン開始
        page.run_task(game_loop)
    # ジャンケンスタートボタンを作成
    start_button = ft.Button(
        content="ジャンケン スタート",
        on_click=on_start_click,
        width=220,
        height=48,
    )

    # 画面が閉じられた時、全ループ停止、カメラ解放、MediaPipe片付けを行う
    page.on_disconnect = stop_app
    page.on_close = stop_app

    # 画面表示
    page.add(
        ft.Column(
            controls=[
                ft.Text("カメラじゃんけん", size=28, weight=ft.FontWeight.BOLD),
                camera_image,
                mode_text,
                ft.Row(
                    controls=[user_hand_text, ft.Text("vs", size=18), pc_hand_text],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=24,
                ),
                status_text,
                start_button,
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=14,
        )
    )

    # カメラ取得を別スレッドで開始
    threading.Thread(target=capture_loop, daemon=True).start()
    # リアルタイム表示をFletのイベントループ上で開始
    page.run_task(preview_loop)

# このファイル直接実行したときにアプリを起動する
if __name__ == "__main__":
    ft.run(main)
