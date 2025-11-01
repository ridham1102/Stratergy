import os
import cudf
import cupy as cp
import numpy as np
import pandas as pd
import datetime
from numba import cuda
import warnings
import subprocess

warnings.filterwarnings('ignore')

def check_gpu():
    """Checks for GPU availability and prints memory information."""
    print("="*70)
    print("🔍 GPU AVAILABILITY CHECK")
    print("="*70)
    try:
        if cuda.is_available():
            print("✅ CUDA is available")
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                for i, line in enumerate(lines):
                    parts = line.split(', ')
                    if len(parts) == 3:
                        gpu_name, total_mem, free_mem = parts
                        print(f"\nGPU {i}: {gpu_name}")
                        print(f"  Total Memory: {float(total_mem)/1024:.2f} GB")
                        print(f"  Free Memory: {float(free_mem)/1024:.2f} GB")
            print("\n✅ Ready for GPU acceleration!")
            return True
        else:
            print("❌ GPU NOT AVAILABLE!")
            return False
    except Exception as e:
        print(f"⚠️  Warning during GPU check: {e}")
        return False

def load_pickle_to_gpu(file_path, required_columns=None):
    """Load pickle file using pandas, select columns, and move to GPU."""
    try:
        df_cpu = pd.read_pickle(file_path)
        if required_columns:
            if not all(col in df_cpu.columns for col in required_columns):
                return None
            df_cpu = df_cpu[required_columns]
        df_gpu = cudf.from_pandas(df_cpu)
        if 'date_time' in df_gpu.columns:
            df_gpu['date_time'] = cudf.to_datetime(df_gpu['date_time'])
        return df_gpu
    except Exception:
        return None

def preload_all_data_to_gpu(fut_dir, opt_dir, start_date, end_date):
    """Preloads all option and future data within a date range to GPU memory."""
    fut_files = sorted([os.path.join(fut_dir, f) for f in os.listdir(fut_dir) if f.endswith(".pkl")])
    opt_files = sorted([os.path.join(opt_dir, f) for f in os.listdir(opt_dir) if f.endswith(".pkl")])
    print(f"\n⚡ Preloading data from {start_date} to {end_date} into GPU memory...")
    fut_data_dict, opt_data_dict = {}, {}
    opt_cols = ['date_time', 'scrip', 'open', 'high', 'low', 'close']
    fut_cols = ['date_time', 'close']
    for opt_file in opt_files:
        try:
            opt_date_str = os.path.basename(opt_file).split('_')[0]
            file_date = pd.to_datetime(opt_date_str, format='%Y%m%d').date()
            if not (start_date <= file_date <= end_date):
                continue
            fut_file_match = [f for f in fut_files if opt_date_str in f]
            if not fut_file_match:
                continue
            opt_df = load_pickle_to_gpu(opt_file, required_columns=opt_cols)
            if opt_df is None or opt_df.empty:
                continue
            fut_df = load_pickle_to_gpu(fut_file_match[0], required_columns=fut_cols)
            if fut_df is None or fut_df.empty:
                continue
            opt_data_dict[file_date] = opt_df
            fut_data_dict[file_date] = fut_df
        except (ValueError, IndexError):
            continue
    print(f"✅ Preloaded {len(opt_data_dict)} days of data to GPU.")
    return fut_data_dict, opt_data_dict

def gpu_select_straddle_strikes(options_now_gpu, future_price, strike_gap):
    """GPU-accelerated straddle strike selection."""
    try:
        rounded_future = round(future_price / strike_gap) * strike_gap
        ce_round_scrip = f"{int(rounded_future)}CE"
        pe_round_scrip = f"{int(rounded_future)}PE"
        round_data = options_now_gpu[options_now_gpu['scrip'].isin([ce_round_scrip, pe_round_scrip])]
        if len(round_data) < 2:
            return None, None
        ce_round_price = float(round_data[round_data['scrip'] == ce_round_scrip]['close'].iloc[0])
        pe_round_price = float(round_data[round_data['scrip'] == pe_round_scrip]['close'].iloc[0])
        syn_future = ce_round_price - pe_round_price + rounded_future
        round_syn = round(syn_future / strike_gap) * strike_gap
        test_strikes = [round_syn, round_syn + strike_gap, round_syn - strike_gap]
        test_scrips_ce = [f"{int(s)}CE" for s in test_strikes]
        test_scrips_pe = [f"{int(s)}PE" for s in test_strikes]
        test_data = options_now_gpu[options_now_gpu['scrip'].isin(test_scrips_ce + test_scrips_pe)]
        min_diff, best_strike = float('inf'), round_syn
        for strike in test_strikes:
            ce_test = test_data[test_data['scrip'] == f"{int(strike)}CE"]
            pe_test = test_data[test_data['scrip'] == f"{int(strike)}PE"]
            if not ce_test.empty and not pe_test.empty:
                diff = abs(float(ce_test['close'].iloc[0]) - float(pe_test['close'].iloc[0]))
                if diff < min_diff:
                    min_diff, best_strike = diff, strike
        return f"{int(best_strike)}CE", f"{int(best_strike)}PE"
    except Exception:
        return None, None

def gpu_select_strangle_strikes(options_now_gpu, future_price, om, strike_gap):
    """GPU-accelerated strangle strike selection."""
    def get_one_om(fp, gap=1000): return ((int(fp/gap)*gap)/100)
    def get_strike(scrip): return int(''.join(filter(str.isdigit, scrip)))
    try:
        target = get_one_om(future_price) * om
        target_od = options_now_gpu[options_now_gpu['close'] >= target].sort_values(by='close')
        if target_od.empty: return None, None
        ce_scrips_df = target_od[target_od['scrip'].str.endswith('CE')]
        pe_scrips_df = target_od[target_od['scrip'].str.endswith('PE')]
        if ce_scrips_df.empty or pe_scrips_df.empty: return None, None
        ce_scrip, pe_scrip = ce_scrips_df['scrip'].iloc[0], pe_scrips_df['scrip'].iloc[0]
        ce_strike, pe_strike = get_strike(ce_scrip), get_strike(pe_scrip)
        ce_scrip_list = [ce_scrip, ce_scrip, ce_scrip, f"{ce_strike-strike_gap}CE", f"{ce_strike+strike_gap}CE"]
        pe_scrip_list = [pe_scrip, f"{pe_strike-strike_gap}PE", f"{pe_strike+strike_gap}PE", pe_scrip, pe_scrip]
        price_data = options_now_gpu[options_now_gpu['scrip'].isin(list(set(ce_scrip_list + pe_scrip_list)))]
        price_dict = {row['scrip']: float(row['close']) for _, row in price_data.to_pandas().iterrows()}
        call_prices = [price_dict.get(s, 0) for s in ce_scrip_list]
        put_prices = [price_dict.get(s, 0) for s in pe_scrip_list]
        call, put = call_prices[0], put_prices[0]
        min_diff, target_2, target_3 = float('inf'), target*2, target*3
        required_call, required_put = None, None
        if (put + call >= target_2) and (abs(put - call) < min_diff) and (put + call <= target_3):
            min_diff = abs(put - call)
            required_call, required_put = call, put
        for i in range(1, 5):
            if (abs(put_prices[i] - call) < min_diff) and (put_prices[i] + call >= target_2) and (put_prices[i] + call <= target_3):
                min_diff, required_call, required_put = abs(put_prices[i] - call), call, put_prices[i]
            if (abs(call_prices[i] - put) < min_diff) and (call_prices[i] + put >= target_2) and (call_prices[i] + put <= target_3):
                min_diff, required_call, required_put = abs(call_prices[i] - put), call_prices[i], put
        if required_call is None: return None, None
        return ce_scrip_list[call_prices.index(required_call)], pe_scrip_list[put_prices.index(required_put)]
    except Exception:
        return None, None

def compute_b120g_pnl_gpu(opt_df_gpu, ce_scrip, pe_scrip, entry_dt, exit_dt, sl, ut_sl):
    """GPU-accelerated PnL computation with vectorized logic."""
    try:
        mask = (((opt_df_gpu['scrip'] == ce_scrip) | (opt_df_gpu['scrip'] == pe_scrip)) & (opt_df_gpu['date_time'] >= entry_dt) & (opt_df_gpu['date_time'] <= exit_dt))
        df = opt_df_gpu[mask].sort_values('date_time').reset_index(drop=True)
        if df.empty: return None
        entry_data = df[df['date_time'] == entry_dt]
        if len(entry_data) < 2: return None
        ce_entry_price = float(entry_data[entry_data['scrip'] == ce_scrip]['close'].iloc[0])
        pe_entry_price = float(entry_data[entry_data['scrip'] == pe_scrip]['close'].iloc[0])
        df_after_entry = df[df['date_time'] > entry_dt]
        if df_after_entry.empty: return {'ce_open': ce_entry_price,'ce_high': ce_entry_price,'ce_low': ce_entry_price,'ce_close': ce_entry_price,'pe_open': pe_entry_price,'pe_high': pe_entry_price,'pe_low': pe_entry_price,'pe_close': pe_entry_price,'sl_hit_leg': 'NONE','sl_hit_time': None,'ut_leg': 'NONE','ut_sl_hit': False,'ut_sl_time': None,'ut_price': None,'ut_sl_price': None,'bpl': 0,'ttplatsl': 0,'utplatsl': 0,'ut_pnl': 0,'total_pnl': 0}
        ce_data = df_after_entry[df_after_entry['scrip'] == ce_scrip]
        pe_data = df_after_entry[df_after_entry['scrip'] == pe_scrip]
        ce_ohlc = {'open': ce_entry_price, 'high': ce_data['high'].max() if not ce_data.empty else ce_entry_price, 'low': ce_data['low'].min() if not ce_data.empty else ce_entry_price, 'close': ce_data['close'].iloc[-1] if not ce_data.empty else ce_entry_price}
        pe_ohlc = {'open': pe_entry_price, 'high': pe_data['high'].max() if not pe_data.empty else pe_entry_price, 'low': pe_data['low'].min() if not pe_data.empty else pe_entry_price, 'close': pe_data['close'].iloc[-1] if not pe_data.empty else pe_entry_price}
        if sl == 0:
            bpl = (ce_entry_price - ce_ohlc['close']) + (pe_entry_price - pe_ohlc['close']) - ((ce_entry_price * 0.01) + (pe_entry_price * 0.01))
            return {'ce_open': ce_ohlc['open'],'ce_high': ce_ohlc['high'],'ce_low': ce_ohlc['low'],'ce_close': ce_ohlc['close'],'pe_open': pe_ohlc['open'],'pe_high': pe_ohlc['high'],'pe_low': pe_ohlc['low'],'pe_close': pe_ohlc['close'],'sl_hit_leg': 'NONE','sl_hit_time': None,'ut_leg': 'NONE','ut_sl_hit': False,'ut_sl_time': None,'ut_price': None,'ut_sl_price': None,'bpl': round(bpl, 2),'ttplatsl': 0,'utplatsl': 0,'ut_pnl': 0,'total_pnl': round(bpl, 2)}
        ce_sl_level, pe_sl_level = ce_entry_price * (1 + sl / 100), pe_entry_price * (1 + sl / 100)
        ce_sl_hits, pe_sl_hits = ce_data[ce_data['high'] >= ce_sl_level], pe_data[pe_data['high'] >= pe_sl_level]
        ce_sl_time, pe_sl_time = (ce_sl_hits['date_time'].min() if not ce_sl_hits.empty else None), (pe_sl_hits['date_time'].min() if not pe_sl_hits.empty else None)
        bpl, ttplatsl, utplatsl, ut_pnl = 0, 0, 0, 0
        sl_hit_leg, sl_hit_time_final, ut_leg, ut_sl_hit, ut_sl_time_final, ut_basis_price, dynamic_ut_sl_level = 'NONE', None, 'NONE', False, None, None, None
        first_leg = 'CE' if (ce_sl_time and pe_sl_time and ce_sl_time <= pe_sl_time) or (ce_sl_time and not pe_sl_time) else 'PE' if pe_sl_time else 'NONE'
        if first_leg == 'NONE':
            bpl = (ce_entry_price - ce_ohlc['close']) + (pe_entry_price - pe_ohlc['close']) - ((ce_entry_price * 0.01) + (pe_entry_price * 0.01))
        else:
            sl_hit_leg, first_sl_time = first_leg, ce_sl_time if first_leg == 'CE' else pe_sl_time
            sl_hit_time_final = first_sl_time
            if first_leg == 'CE':
                ttplatsl = (ce_entry_price - ce_sl_level) - (ce_entry_price * 0.01)
                ut_leg, other_leg_data_at_sl, ut_leg_data_after_sl, final_close = 'PE', pe_data[pe_data['date_time'] <= first_sl_time], pe_data[pe_data['date_time'] > first_sl_time], pe_ohlc['close']
            else:
                ttplatsl = (pe_entry_price - pe_sl_level) - (pe_entry_price * 0.01)
                ut_leg, other_leg_data_at_sl, ut_leg_data_after_sl, final_close = 'CE', ce_data[ce_data['date_time'] <= first_sl_time], ce_data[ce_data['date_time'] > first_sl_time], ce_ohlc['close']
            if not other_leg_data_at_sl.empty:
                other_price_at_sl = float(other_leg_data_at_sl['close'].iloc[-1])
                utplatsl = ((pe_entry_price if first_leg == 'CE' else ce_entry_price) - other_price_at_sl) - ((pe_entry_price if first_leg == 'CE' else ce_entry_price) * 0.01)
                ut_sl_level = other_price_at_sl * (1 + ut_sl / 100)
                ut_basis_price, dynamic_ut_sl_level = other_price_at_sl, ut_sl_level
                ut_sl_hits = ut_leg_data_after_sl[ut_leg_data_after_sl['high'] >= ut_sl_level]
                if not ut_sl_hits.empty:
                    ut_sl_hit, ut_sl_time_final = True, ut_sl_hits['date_time'].min()
                    ut_pnl = other_price_at_sl - ut_sl_level
                else:
                    ut_pnl = other_price_at_sl - final_close
        total_pnl = bpl + ttplatsl + utplatsl + ut_pnl
        return {'ce_open': ce_ohlc['open'],'ce_high': ce_ohlc['high'],'ce_low': ce_ohlc['low'],'ce_close': ce_ohlc['close'],'pe_open': pe_ohlc['open'],'pe_high': pe_ohlc['high'],'pe_low': pe_ohlc['low'],'pe_close': pe_ohlc['close'],'sl_hit_leg': sl_hit_leg,'sl_hit_time': sl_hit_time_final.time() if sl_hit_time_final else None,'ut_leg': ut_leg,'ut_sl_hit': ut_sl_hit,'ut_sl_time': ut_sl_time_final.time() if ut_sl_time_final else None,'ut_price': round(ut_basis_price, 2) if ut_basis_price else None,'ut_sl_price': round(dynamic_ut_sl_level, 2) if dynamic_ut_sl_level else None,'bpl': round(bpl, 2),'ttplatsl': round(ttplatsl, 2),'utplatsl': round(utplatsl, 2),'ut_pnl': round(ut_pnl, 2),'total_pnl': round(total_pnl, 2)}
    except Exception:
        return None

def process_b120g_strategy_gpu(fut_dir, opt_dir, params_csv, output_csv, strike_gap=50):
    """Main GPU-accelerated processing function."""
    try:
        params_df = pd.read_csv(params_csv)
        params_df.columns = params_df.columns.str.strip()
        params_df['start_date'] = pd.to_datetime(params_df['start_date'], format='%d-%m-%Y', errors='coerce')
        params_df['end_date'] = pd.to_datetime(params_df['end_date'], format='%d-%m-%Y', errors='coerce')
        params_df = params_df.dropna(subset=['start_date', 'end_date'])
        print(f"\n✅ Loaded {len(params_df)} parameter combinations")
    except Exception as e:
        print(f"❌ Error loading parameters: {e}")
        return
    all_results = []
    for param_idx, param_row in params_df.iterrows():
        print(f"\n{'='*70}\n📊 Processing Parameter Set {param_idx + 1}/{len(params_df)}\n{'='*70}")
        try:
            entry_exit_times = []
            for i in range(1, 6):
                entry_col, exit_col = (f'entry_time_{i}', f'exit_time_{i}') if i > 1 else ('entry_time', 'exit_time')
                if entry_col in param_row and exit_col in param_row and pd.notna(param_row[entry_col]) and pd.notna(param_row[exit_col]):
                    entry_time = pd.to_datetime(str(param_row[entry_col]).strip()).time()
                    exit_time = pd.to_datetime(str(param_row[exit_col]).strip()).time()
                    session_sl = float(param_row.get(f'sl_{i}', param_row.get('sl', 0)))
                    session_ut_sl = float(param_row.get(f'ut_sl_{i}', param_row.get('ut_sl', 0)))
                    session_om = float(param_row.get(f'om_{i}', param_row.get('om', 0)))
                    entry_exit_times.append((i, entry_time, exit_time, session_sl, session_ut_sl, session_om))
            if not entry_exit_times: continue
            start_date, end_date = param_row['start_date'].date(), param_row['end_date'].date()
            fut_data_dict, opt_data_dict = preload_all_data_to_gpu(fut_dir, opt_dir, start_date, end_date)
            if not opt_data_dict: continue
            for file_date in sorted(opt_data_dict.keys()):
                opt_df_gpu, fut_df_gpu = opt_data_dict[file_date], fut_data_dict[file_date]
                day_result = {'date': file_date}
                for session_num, entry_time, exit_time, session_sl, session_ut_sl, session_om in entry_exit_times:
                    start_dt, end_dt = datetime.datetime.combine(file_date, entry_time), datetime.datetime.combine(file_date, exit_time)
                    search_dt = start_dt
                    actual_entry_dt, selected_ce, selected_pe = None, None, None
                    while search_dt <= end_dt:
                        future_check = fut_df_gpu[fut_df_gpu['date_time'] == search_dt]
                        options_check = opt_df_gpu[opt_df_gpu['date_time'] == search_dt]
                        if future_check.empty or options_check.empty:
                            search_dt += datetime.timedelta(minutes=1)
                            continue
                        future_price = float(future_check['close'].iloc[0])
                        if session_om > 0:
                            selected_ce, selected_pe = gpu_select_strangle_strikes(options_check, future_price, session_om, strike_gap)
                        else:
                            selected_ce, selected_pe = gpu_select_straddle_strikes(options_check, future_price, strike_gap)
                        if selected_ce and selected_pe:
                             actual_entry_dt = search_dt
                             break
                        search_dt += datetime.timedelta(minutes=1)
                    if actual_entry_dt:
                        session_result = compute_b120g_pnl_gpu(opt_df_gpu, selected_ce, selected_pe, actual_entry_dt, end_dt, session_sl, session_ut_sl)
                        if session_result:
                            for key, value in session_result.items():
                                day_result[f'{key}_{session_num}'] = value
                            day_result[f'ce_strike_{session_num}'], day_result[f'pe_strike_{session_num}'] = selected_ce, selected_pe
                if len(day_result) > 1: all_results.append(day_result)
            del fut_data_dict, opt_data_dict
            cp.get_default_memory_pool().free_all_blocks()
        except Exception as e:
            print(f"❌ Error with parameter set {param_idx + 1}: {e}")
            continue
    if all_results:
        df = pd.DataFrame(all_results).sort_values('date')
        pnl_cols = [col for col in df.columns if 'total_pnl_' in col]
        if pnl_cols:
            df['total_pnl_all_sessions'] = df[pnl_cols].sum(axis=1)
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"\n💾 Saved {len(all_results)} results to {output_csv}")
        print("\n" + "="*70 + "\n📊 B120G STRATEGY SUMMARY (GPU-ACCELERATED)\n" + "="*70)
        print(f"Total Trading Days: {len(df)}")
        if 'total_pnl_all_sessions' in df.columns:
            print(f"Profitable Days: {(df['total_pnl_all_sessions'] > 0).sum()}/{len(df)} ({(df['total_pnl_all_sessions'] > 0).mean():.2%})")
            print(f"Total P&L: {df['total_pnl_all_sessions'].sum():.2f}")
            print(f"Avg P&L per Day: {df['total_pnl_all_sessions'].mean():.2f}")
        print("="*70)

if __name__ == "__main__":
    if not check_gpu():
        raise SystemExit("❌ GPU not found. Please ensure CUDA is installed and a GPU is available.")

    # --- 🔧 CONFIGURATION ---
    # IMPORTANT: Update these paths to match your local machine's setup
    fut_dir = "D:/pickle/Nifty Future"
    opt_dir = "D:/pickle/Nifty Options"
    params_csv = "C:/Users/aridh/Downloads/Parameters.csv"
    output_csv = 'D:/output/B120G_Results_GPU.csv'
    strike_gap = 50  # 50 for Nifty, 100 for Bank Nifty
    # -------------------------

    print(f"\n✅ Using paths:\n  Futures: {fut_dir}\n  Options: {opt_dir}\n  Parameters: {params_csv}\n  Output: {output_csv}")

    process_b120g_strategy_gpu(fut_dir, opt_dir, params_csv, output_csv, strike_gap)

    cp.get_default_memory_pool().free_all_blocks()
    print("\n🧹 GPU memory cleared.\n✅ ALL DONE!")
