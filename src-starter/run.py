import argparse
import sys
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkRuntime, MemcpyDataType, MemcpyOrder

CASE_PARAMS = {
    "baseline":   {"P": 4, "d_dim": 32, "rows_per_pe": 128, "K": 16},
    "k_eq_1":     {"P": 2, "d_dim": 32, "rows_per_pe": 256, "K": 1},
    "k_large":    {"P": 2, "d_dim": 16, "rows_per_pe": 256, "K": 256},
    "uneven":     {"P": 4, "d_dim": 32, "rows_per_pe": 64,  "K": 16},
    "all_equal":  {"P": 2, "d_dim": 16, "rows_per_pe": 256, "K": 16},
    "duplicates": {"P": 2, "d_dim": 16, "rows_per_pe": 256, "K": 8},
}


def generate_mock_case(case_name):
    params = CASE_PARAMS[case_name]
    P = params["P"]
    d = params["d_dim"]
    rows_per_pe = params["rows_per_pe"]
    K = params["K"]
    N = P * P * rows_per_pe

    np.random.seed(hash(case_name) % (2**32))

    if case_name == "all_equal":
        db_matrix = np.ones((N, d), dtype=np.float32)
        query_vec = np.zeros(d, dtype=np.float32)
    elif case_name == "duplicates":
        db_half = np.random.rand(N // 2, d).astype(np.float32)
        db_matrix = np.vstack([db_half, db_half])
        query_vec = np.random.rand(d).astype(np.float32)
    else:
        db_matrix = np.random.rand(N, d).astype(np.float32)
        query_vec = np.random.rand(d).astype(np.float32)

    diffs = db_matrix - query_vec
    dists = np.sum(diffs**2, axis=1)

    expected_idx = np.argsort(dists, kind='stable')[:K].astype(np.uint32)
    expected_dist = dists[expected_idx].astype(np.float32)

    return P, d, rows_per_pe, K, db_matrix, query_vec, expected_dist, expected_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True,
                        help="Directory containing compiled out")
    parser.add_argument("--case", required=True, help="Test case name")
    args = parser.parse_args()

    if args.case not in CASE_PARAMS:
        print(f"Unknown case: {args.case}")
        sys.exit(1)

    P, d, rows_per_pe, K, db_matrix, query_vec, expected_dist, expected_idx = generate_mock_case(
        args.case)

    runner = SdkRuntime(args.name)

    q_sym = runner.get_id("query_symbol")
    db_sym = runner.get_id("db_symbol")
    out_d_sym = runner.get_id("out_dist")
    out_i_sym = runner.get_id("out_idx")

    runner.load()
    runner.run()

    try:
        # --- H2D ---
        for y in range(P):
            for x in range(P):
                # 逐顆寫入 Query 向量
                runner.memcpy_h2d(q_sym, query_vec, x, y, 1, 1, d,
                                  streaming=False, order=MemcpyOrder.ROW_MAJOR,
                                  data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

                pe_id = y * P + x
                start_row = pe_id * rows_per_pe
                end_row = start_row + rows_per_pe
                chunk = db_matrix[start_row:end_row, :]

                # 寫入專屬的資料庫分片
                runner.memcpy_h2d(db_sym, chunk.flatten(), x, y, 1, 1, rows_per_pe * d,
                                  streaming=False, order=MemcpyOrder.ROW_MAJOR,
                                  data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)

        # 觸發計算
        runner.launch("compute", nonblock=False)

        # --- D2H ---
        out_dist = np.zeros(K, dtype=np.float32)
        out_idx = np.zeros(K, dtype=np.uint32)

        # 從 PE(P-1, P-1) 讀回最終答案
        runner.memcpy_d2h(out_dist, out_d_sym, P - 1, P - 1, 1, 1, K,
                          streaming=False, order=MemcpyOrder.ROW_MAJOR,
                          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
        runner.memcpy_d2h(out_idx, out_i_sym, P - 1, P - 1, 1, 1, K,
                          streaming=False, order=MemcpyOrder.ROW_MAJOR,
                          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
    finally:
        runner.stop()

    # 驗證
    dist_ok = np.allclose(out_dist, expected_dist, atol=1e-3)
    idx_ok = np.array_equal(out_idx, expected_idx)

    if dist_ok and idx_ok:
        print(f"PASS: {args.case}")
    else:
        print(f"FAIL: {args.case}")
        print(f"Expected Dist: {expected_dist[:5]}...")
        print(f"Device Dist:   {out_dist[:5]}...")
        print(f"Expected Idx:  {expected_idx[:5]}...")
        print(f"Device Idx:    {out_idx[:5]}...")
        sys.exit(1)


if __name__ == "__main__":
    main()
