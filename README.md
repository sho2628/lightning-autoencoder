# PyTorch Lightning AutoEncoder (Tutorial Refactoring)

PyTorch Lightning 公式チュートリアル「Lightning in 15 minutes」の AutoEncoder コードをベースに、再現性・可読性・保守性を高めるリファクタリングを行ったプロジェクトです。

## 主な改善ポイント

1. **パッケージ管理の厳密化 (`uv`)**
   - `pyproject.toml` と `uv.lock` により依存ライブラリのバージョンを固定し、環境再現性を担保しました。
2. **ディレクトリ構造の整理とモジュール分割**
   - モデル定義 (`src/model.py`)、学習スクリプト (`src/train.py`)、テストコード (`tests/test_model.py`) に役割を分離しました。
   - データ保存先を相対パス (`./data`) に統一し、`data/` や `models/` を `.gitignore` に登録しました。
3. **型ヒント（Type Hints）の付与**
   - すべての関数・メソッドの引数および戻り値に型ヒントを明記し、可読性と安全性を向上させました。
4. **再現性の確保**
   - `L.seed_everything(42)` を導入し、乱数シードを固定しました。
5. **`pytest` による自動テストの実装**
   - `@pytest.fixture` によるテスト用モデルの共通化、`@pytest.mark.parametrize` による複数バッチサイズ検証、`pytest.raises` による異常系テスト、および `fast_dev_run=True` による学習ステップ検証を実装しました。

## 実行方法

### 環境構築

    uv sync

### テストの実行

    uv run pytest -v

### 学習の実行

    uv run python -m src.train
