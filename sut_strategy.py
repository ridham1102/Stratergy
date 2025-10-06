import os
import pandas as pd
import numpy as np
import datetime
import re

def process_sut_with_parameters(fut_dir, opt_dir, params_csv, dte_csv, output_csv, strike_gap=50, index_name='nifty'):

    try:
        params_df = pd.read_csv(params_csv)
        params_df.columns = params_df.columns.str.strip()

        params_df['start_date'] = pd.to_datetime(params_df['start_date'], format='%d-%m-%Y', errors='coerce')
        params_df['end_date'] = pd.to_datetime(params_df['end_date'], format='%d-%m-%Y', errors='coerce')

        invalid_rows = params_df[params_df['start_date'].isna() | params_df['end_date'].isna()]
        if not invalid_rows.empty:
            print(f"Warning: Found {len(invalid_rows)} rows with invalid dates")
            params_df = params_df.dropna(subset=['start_date', 'end_date'])

        print(f"Loaded {len(params_df)} valid parameter combinations")

    except Exception as e:
        print(f"Error loading parameters CSV: {e}")
        return

    fut_files = sorted([os.path.join(fut_dir, f) for f in os.listdir(fut_dir) if f.endswith(".pkl")])
    opt_files = sorted([os.path.join(opt_dir, f) for f in os.listdir(opt_dir) if f.endswith(".pkl")])

    print(f"Found {len(opt_files)} option files and {len(fut_files)} future files")

    all_results = []

    for param_idx, param_row in params_df.iterrows():
        print(f"\nProcessing Parameter Set {param_idx + 1}/{len(params_df)}")

        try:
            entry_time = datetime.datetime.strptime(str(param_row['entry_time']).strip(), "%H:%M:%S").time()
            exit_time = datetime.datetime.strptime(str(param_row['exit_time']).strip(), "%H:%M:%S").time()
            sl = float(param_row['sl'])
            intra_sl = float(param_row['intra_sl'])
            ut_sl = float(param_row['ut_sl'])
            start_date = param_row['start_date'].date()
            end_date = param_row['end_date'].date()

            start_dte = int(param_row['start_dte']) if 'start_dte' in param_row else 5
            end_dte = int(param_row['end_dte']) if 'end_dte' in param_row else 0

            om = float(param_row['om']) if 'om' in param_row and pd.notna(param_row['om']) else 0
            ut_om = float(param_row['ut_om']) if 'ut_om' in param_row and pd.notna(param_row['ut_om']) else 0
            ut_order_side = str(param_row['ut_order_side']).strip().upper() if 'ut_order_side' in param_row else 'SELL'
            ut_method = str(param_row['ut_method']).strip().upper() if 'ut_method' in param_row else 'HL'

            print(f"  Entry: {entry_time}, Exit: {exit_time}")
            print(f"  SL: {sl}%, Intra SL: {intra_sl}%, UT SL: {ut_sl}%")
            print(f"  DTE Range: {start_dte} to {end_dte}")
            print(f"  Mode: {'Strangle' if om > 0 else 'Straddle'} (OM={om}, UT_OM={ut_om})")

            param_trade_count = 0

            print(f"  Finding weekly trades using DTE CSV...")
            weekly_trades = find_weekly_trades_with_dte_csv(opt_files, dte_csv, start_date, end_date, start_dte, end_dte, index_name)
            print(f"  Found {len(weekly_trades)} weekly trade opportunities")

            for trade_info in weekly_trades:
                try:
                    entry_date = trade_info['entry_date']
                    exit_date = trade_info['exit_date']
                    expiry_date = trade_info['expiry_date']

                    print(f"    Trade: Entry={entry_date} (DTE={trade_info['entry_dte']}), Exit={exit_date} (DTE={trade_info['exit_dte']}), Expiry={expiry_date}, Days={trade_info['day_count']}")

                    result = execute_weekly_sut_strategy(
                        fut_dir, opt_dir, fut_files, opt_files,
                        entry_date, exit_date, expiry_date,
                        entry_time, exit_time,
                        sl, intra_sl, ut_sl, strike_gap,
                        index_name, om, ut_om, ut_order_side, ut_method,
                        trade_info['entry_dte'], trade_info['exit_dte']
                    )

                    if result:
                        all_results.append(result)
                        param_trade_count += 1
                        print(f"      ✓ Trade recorded: PNL={result['total_pnl']:.2f}")
                    else:
                        print(f"      ✗ No valid trade")

                except Exception as e:
                    print(f"      Error: {e}")
                    continue

            print(f"  Completed: {param_trade_count} trades")

        except Exception as e:
            print(f"  Error with parameter {param_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue

    if all_results:
        df = pd.DataFrame(all_results)

        df = df.rename(columns={
            'day_count': 'DayCount',
            'entry_time': 'EntryTime',
            'future_price': 'Future',
            'ce_strike': 'CE.Strike',
            'pe_strike': 'PE.Strike',
            'std_entry': 'STD.Open',
            'std_high': 'STD.High',
            'std_low': 'STD.Low',
            'std_close_price': 'STD.Close',
            'std_sl_price': 'STD.SL.Price',
            'std_intra_sl_price': 'STD.IntraSL.Price',
            'std_sl_flag': 'STD.SL.Flag',
            'std_intra_sl_flag': 'STD.IntraSL.Flag',
            'std_sl_time': 'STD.SL.Time',
            'ut_strike': 'UT.Strike',
            'ut_open': 'UT.Open',
            'ut_high': 'UT.High',
            'ut_low': 'UT.Low',
            'ut_close_price': 'UT.Close',
            'ut_sl_price': 'UT.SL.Price',
            'ut_sl_flag': 'UT.SL.Flag',
            'ut_sl_time': 'UT.SL.Time',
            'std_pnl': 'STD.PNL',
            'ut_pnl': 'UT.PNL',
            'total_pnl': 'Total.PNL'
        })

        df.to_csv(output_csv, index=False)
        print(f"\n{'='*60}")
        print(f"✓ Saved {len(all_results)} results to {output_csv}")

        print("\n" + "="*60)
        print("STRATEGY SUMMARY")
        print("="*60)
        print(f"Total Trades: {len(df)}")
        print(f"Profitable: {(df['Total.PNL'] > 0).sum()}/{len(df)} ({(df['Total.PNL'] > 0).mean():.2%})")
        print(f"Total P&L: {df['Total.PNL'].sum():.2f}")
        print(f"Avg P&L: {df['Total.PNL'].mean():.2f}")

    else:
        print("\n✗ No results generated.")


def load_dte_mapping(dte_csv_path, index_name='NIFTY'):
    """Load DTE mapping from CSV file"""
    try:
        dte_df = pd.read_csv(dte_csv_path)
        dte_df['Date'] = pd.to_datetime(dte_df['Date'], format='%d-%m-%Y', errors='coerce')

        # Remove rows where Date is NaT
        dte_df = dte_df.dropna(subset=['Date'])

        dte_map = {}
        column_name = index_name.upper()

        for _, row in dte_df.iterrows():
            # Skip rows where DTE is NaN, empty, or non-numeric
            if pd.notna(row[column_name]) and str(row[column_name]).strip() != '':
                try:
                    dte_value = int(float(row[column_name]))
                    dte_map[row['Date'].date()] = dte_value
                except (ValueError, KeyError, TypeError):
                    continue

        print(f"    Loaded {len(dte_map)} dates with valid DTE values")
        return dte_map

    except Exception as e:
        print(f"    Error loading DTE CSV: {e}")
        return {}


def find_weekly_trades_with_dte_csv(opt_files, dte_csv_path, start_date, end_date, start_dte, end_dte, index_name='NIFTY'):
    """Find weekly trades using DTE CSV mapping"""

    dte_map = load_dte_mapping(dte_csv_path, index_name)
    if not dte_map:
        return []

    weekly_trades = []
    date_expiry_map = {}

    for opt_file in opt_files:
        try:
            basename = os.path.basename(opt_file)
            date_match = re.search(r'(\d{4}-\d{2}-\d{2})', basename)
            if not date_match:
                continue

            file_date = datetime.datetime.strptime(date_match.group(1), '%Y-%m-%d').date()
            if not (start_date <= file_date <= end_date and file_date in dte_map):
                continue

            dte_value = dte_map[file_date]
            opt_df = pd.read_pickle(opt_file)

            if 'expiry_date' in opt_df.columns and not opt_df.empty:
                expiry_str = opt_df['expiry_date'].iloc[0]
                expiry_date = pd.to_datetime(expiry_str).date()

                date_expiry_map[file_date] = {'dte': dte_value, 'expiry_date': expiry_date}
        except Exception:
            continue

    expiry_groups = {}
    for date, info in date_expiry_map.items():
        expiry = info['expiry_date']
        if expiry not in expiry_groups:
            expiry_groups[expiry] = []
        expiry_groups[expiry].append((date, info['dte']))

    for expiry_date, dates_dte in sorted(expiry_groups.items()):
        dates_dte = sorted(dates_dte, key=lambda x: x[0])

        entry_candidate = None
        min_dte_diff = float('inf')

        # Find the best entry date by closest DTE
        for date, dte in dates_dte:
            if dte >= end_dte: # Entry DTE must be greater than or equal to exit DTE
                diff = abs(dte - start_dte)
                if diff < min_dte_diff:
                    min_dte_diff = diff
                    entry_candidate = {'date': date, 'dte': dte}
                # If the difference is the same, prefer the one with higher DTE
                elif diff == min_dte_diff and entry_candidate and dte > entry_candidate['dte']:
                    entry_candidate = {'date': date, 'dte': dte}


        if not entry_candidate:
            continue

        # Find the exit date
        exit_date_found = None
        for date, dte in reversed(dates_dte):
            if dte == end_dte:
                exit_date_found = date
                break

        if exit_date_found and entry_candidate['date'] <= exit_date_found:
            weekly_trades.append({
                'entry_date': entry_candidate['date'],
                'exit_date': exit_date_found,
                'expiry_date': expiry_date,
                'entry_dte': entry_candidate['dte'],
                'exit_dte': end_dte,
                'day_count': entry_candidate['dte'] - end_dte
            })

    return weekly_trades


def execute_weekly_sut_strategy(fut_dir, opt_dir, fut_files, opt_files,
                                entry_date, exit_date, expiry_date,
                                entry_time, exit_time,
                                sl, intra_sl, ut_sl, strike_gap,
                                index_name='nifty', om=0, ut_om=0,
                                ut_order_side='SELL', ut_method='HL',
                                actual_entry_dte=None, actual_exit_dte=None):

    def get_one_om(future_price, strike_gap=1000):
        return ((int(future_price/strike_gap)*strike_gap)/100)

    def get_strike(scrip):
        return int(''.join(filter(str.isdigit, scrip)))

    def get_file_for_date(date, file_list, is_future=False):
        date_str = date.strftime('%Y-%m-%d')
        suffix = '_future.pkl' if is_future else '.pkl'
        for f in file_list:
            if date_str in f and f.endswith(suffix):
                return f
        return None

    try:
        entry_opt_file = get_file_for_date(entry_date, opt_files, is_future=False)
        entry_fut_file = get_file_for_date(entry_date, fut_files, is_future=True)

        if not entry_opt_file or not entry_fut_file:
            return None

        entry_opt_df = pd.read_pickle(entry_opt_file)
        entry_fut_df = pd.read_pickle(entry_fut_file)

        entry_opt_df['date_time'] = pd.to_datetime(entry_opt_df['date_time'])
        entry_fut_df['date_time'] = pd.to_datetime(entry_fut_df['date_time'])

        start_dt = datetime.datetime.combine(entry_date, entry_time)
        future_data = entry_fut_df[entry_fut_df['date_time'] == start_dt]

        if future_data.empty:
            return None

        future_price = future_data['close'].iloc[0]
        options_now = entry_opt_df[entry_opt_df['date_time'] == start_dt]

        if options_now.empty:
            return None

        # Strike selection logic from original SUT code
        if om > 0:
            # Strangle logic
            one_om = get_one_om(future_price)
            target = one_om * om
            target_od = options_now[options_now['close'] >= target].sort_values(by='close')

            if target_od.empty:
                return None

            ce_scrips = target_od[target_od['scrip'].str.endswith('CE')]
            pe_scrips = target_od[target_od['scrip'].str.endswith('PE')]

            if ce_scrips.empty or pe_scrips.empty:
                return None

            ce_scrip = ce_scrips['scrip'].iloc[0]
            pe_scrip = pe_scrips['scrip'].iloc[0]

            ce_strike = get_strike(ce_scrip)
            pe_strike = get_strike(pe_scrip)

            ce_scrip_list = [ce_scrip, ce_scrip, ce_scrip, f"{ce_strike-strike_gap}CE", f"{ce_strike+strike_gap}CE"]
            pe_scrip_list = [pe_scrip, f"{pe_strike-strike_gap}PE", f"{pe_strike+strike_gap}PE", pe_scrip, pe_scrip]

            call_prices, put_prices = [], []
            for z in range(5):
                try:
                    ce_data = options_now[options_now['scrip'] == ce_scrip_list[z]]
                    call_prices.append(ce_data['close'].iloc[0] if not ce_data.empty else 0)
                except:
                    call_prices.append(0)
                try:
                    pe_data = options_now[options_now['scrip'] == pe_scrip_list[z]]
                    put_prices.append(pe_data['close'].iloc[0] if not pe_data.empty else 0)
                except:
                    put_prices.append(0)

            call, put = call_prices[0], put_prices[0]
            min_diff = float('inf')
            target_2, target_3 = target*2, target*3

            diff = abs(put - call)
            required_call, required_put = None, None

            if (put + call >= target_2) and (min_diff > diff) and (put + call <= target_3):
                min_diff = diff
                required_call, required_put = call, put

            for i in range(1, 5):
                if (min_diff > abs(put_prices[i] - call)) and \
                   (put_prices[i] + call >= target_2) and \
                   (put_prices[i] + call <= target_3):
                    min_diff = abs(put_prices[i] - call)
                    required_call, required_put = call, put_prices[i]

                if (min_diff > abs(call_prices[i] - put)) and \
                   (call_prices[i] + put >= target_2) and \
                   (call_prices[i] + put <= target_3):
                    min_diff = abs(call_prices[i] - put)
                    required_call, required_put = call_prices[i], put

            if required_call is None or required_put is None:
                return None

            best_ce_scrip = ce_scrip_list[call_prices.index(required_call)]
            best_pe_scrip = pe_scrip_list[put_prices.index(required_put)]
            best_ce_strike = get_strike(best_ce_scrip)
            best_pe_strike = get_strike(best_pe_scrip)
        else:
            # Straddle logic
            rounded_future = round(future_price / strike_gap) * strike_gap

            ce_round_data = options_now[options_now['scrip'].str.endswith(f"{int(rounded_future)}CE")]
            pe_round_data = options_now[options_now['scrip'].str.endswith(f"{int(rounded_future)}PE")]

            if ce_round_data.empty or pe_round_data.empty:
                return None

            ce_round_price = ce_round_data['close'].iloc[0]
            pe_round_price = pe_round_data['close'].iloc[0]

            syn_future = ce_round_price - pe_round_price + rounded_future
            round_syn = round(syn_future / strike_gap) * strike_gap

            test_strikes = [round_syn, round_syn + strike_gap, round_syn - strike_gap]
            min_diff, best_strike = float('inf'), round_syn

            for strike in test_strikes:
                ce_test = options_now[options_now['scrip'].str.endswith(f"{int(strike)}CE")]
                pe_test = options_now[options_now['scrip'].str.endswith(f"{int(strike)}PE")]

                if not ce_test.empty and not pe_test.empty:
                    ce_price = ce_test['close'].iloc[0]
                    pe_price = pe_test['close'].iloc[0]
                    diff = abs(ce_price - pe_price)
                    if diff < min_diff:
                        min_diff, best_strike = diff, strike

            best_ce_scrip = options_now[options_now['scrip'].str.endswith(f"{int(best_strike)}CE")]['scrip'].iloc[0]
            best_pe_scrip = options_now[options_now['scrip'].str.endswith(f"{int(best_strike)}PE")]['scrip'].iloc[0]
            best_ce_strike = int(best_strike)
            best_pe_strike = int(best_strike)

        ce_entry_data = options_now[options_now['scrip'] == best_ce_scrip]
        pe_entry_data = options_now[options_now['scrip'] == best_pe_scrip]

        if ce_entry_data.empty or pe_entry_data.empty:
            return None

        std_entry_premium = ce_entry_data['close'].iloc[0] + pe_entry_data['close'].iloc[0]
        sl_level = std_entry_premium * (1 + sl/100)
        intra_sl_level = std_entry_premium * (1 + intra_sl/100)

        # Load all data for tracking
        all_opt_data = []
        current_date = entry_date

        while current_date <= exit_date:
            opt_file = get_file_for_date(current_date, opt_files, is_future=False)

            if opt_file:
                opt_df_day = pd.read_pickle(opt_file)
                opt_df_day['date_time'] = pd.to_datetime(opt_df_day['date_time'])
                all_opt_data.append(opt_df_day)

            current_date += datetime.timedelta(days=1)

        if not all_opt_data:
            return None

        opt_df = pd.concat(all_opt_data, ignore_index=True)

        end_dt = datetime.datetime.combine(exit_date, exit_time)
        mask = (opt_df['date_time'] > start_dt) & (opt_df['date_time'] <= end_dt)
        ce_week_data = opt_df[mask & (opt_df['scrip'] == best_ce_scrip)]
        pe_week_data = opt_df[mask & (opt_df['scrip'] == best_pe_scrip)]

        if ce_week_data.empty or pe_week_data.empty:
            return None

        merged = pd.merge(ce_week_data[['date_time', 'open', 'high', 'low', 'close']],
                          pe_week_data[['date_time', 'open', 'high', 'low', 'close']],
                          on='date_time', suffixes=('_ce', '_pe'))

        if merged.empty:
            return None

        # Proper high/low calculation
        merged['combined_high'] = np.maximum(merged['high_ce'] + merged['low_pe'],
                                           merged['low_ce'] + merged['high_pe'])
        merged['combined_low'] = np.minimum(merged['high_ce'] + merged['low_pe'],
                                          merged['low_ce'] + merged['high_pe'])
        merged['combined_close'] = merged['close_ce'] + merged['close_pe']

        std_week_high = merged['combined_high'].max()
        std_week_low = merged['combined_low'].min()
        std_eod_price = merged['combined_close'].iloc[-1]

        sl_hit_idx = None
        sl_hit_date = None
        std_exit_type = None

        for idx, row in merged.iterrows():
            if sl_hit_idx is None:
                if row['combined_high'] >= sl_level:
                    sl_hit_idx = idx
                    sl_hit_date = row['date_time'].date()
                    std_exit_type = "SL_HIGH"
                    break

        std_sl_flag = sl_hit_idx is not None
        std_sl_time = merged.loc[sl_hit_idx, 'date_time'].time() if std_sl_flag else None

        # Initialize UT variables
        ut_strike, ut_scrip, ut_open, ut_high, ut_low, ut_pnl = None, '', 0, 0, 0, 0
        ut_sl_flag, ut_sl_time, ut_sl_level = False, None, 0
        ut_exit_price, ut_eod_price = 0, 0
        ut_exit_type = None
        ut_sl_date = None

        # UT Logic
        if std_sl_flag:
            sl_hit_time = merged.loc[sl_hit_idx, 'date_time']

            try:
                sl_date = sl_hit_time.date()
                sl_fut_file = get_file_for_date(sl_date, fut_files, is_future=True)

                if sl_fut_file:
                    sl_fut_df = pd.read_pickle(sl_fut_file)
                    sl_fut_df['date_time'] = pd.to_datetime(sl_fut_df['date_time'])

                    sl_future_data = sl_fut_df[sl_fut_df['date_time'] == sl_hit_time]
                    sl_future = sl_future_data['close'].iloc[0] if not sl_future_data.empty else future_price

                    ut_options = opt_df[opt_df['date_time'] >= sl_hit_time]

                    if not ut_options.empty:
                        ut_entry_time = ut_options['date_time'].iloc[0]
                        ut_options_now = opt_df[opt_df['date_time'] == ut_entry_time]

                        if not ut_options_now.empty:
                            ut_strike = round(sl_future / strike_gap) * strike_gap # Fallback
                            if ut_om > 0:
                                one_om_ut = get_one_om(sl_future, strike_gap=1000)
                                target_ut = one_om_ut * ut_om
                                target_od_ut = ut_options_now[ut_options_now['close'] >= target_ut].sort_values(by='close')

                                if not target_od_ut.empty:
                                    ce_scrips_ut = target_od_ut[target_od_ut['scrip'].str.endswith('CE')]
                                    pe_scrips_ut = target_od_ut[target_od_ut['scrip'].str.endswith('PE')]

                                    if not ce_scrips_ut.empty and not pe_scrips_ut.empty:
                                        ce_scrip_ut = ce_scrips_ut['scrip'].iloc[0]
                                        pe_scrip_ut = pe_scrips_ut['scrip'].iloc[0]

                                        ce_strike_ut = get_strike(ce_scrip_ut)
                                        pe_strike_ut = get_strike(pe_scrip_ut)

                                        final_ce_strike, final_pe_strike = ce_strike_ut, pe_strike_ut

                                        ce_list_ut = [ce_scrip_ut, ce_scrip_ut, ce_scrip_ut, f"{ce_strike_ut-strike_gap}CE", f"{ce_strike_ut+strike_gap}CE"]
                                        pe_list_ut = [pe_scrip_ut, f"{pe_strike_ut-strike_gap}PE", f"{pe_strike_ut+strike_gap}PE", pe_scrip_ut, pe_scrip_ut]

                                        call_prices_ut = [ut_options_now[ut_options_now['scrip'] == s]['close'].iloc[0] if not ut_options_now[ut_options_now['scrip'] == s].empty else 0 for s in ce_list_ut]
                                        put_prices_ut = [ut_options_now[ut_options_now['scrip'] == s]['close'].iloc[0] if not ut_options_now[ut_options_now['scrip'] == s].empty else 0 for s in pe_list_ut]

                                        call_ut, put_ut = call_prices_ut[0], put_prices_ut[0]
                                        min_diff_ut = float('inf')
                                        target_2_ut, target_3_ut = target_ut*2, target_ut*3

                                        required_call_ut, required_put_ut = None, None
                                        if (put_ut + call_ut >= target_2_ut) and (abs(put_ut - call_ut) < min_diff_ut) and (put_ut + call_ut <= target_3_ut):
                                            min_diff_ut = abs(put_ut - call_ut)
                                            required_call_ut, required_put_ut = call_ut, put_ut

                                        for i in range(1, 5):
                                            if put_prices_ut[i] > 0 and (put_prices_ut[i] + call_ut >= target_2_ut) and (abs(put_prices_ut[i] - call_ut) < min_diff_ut) and (put_prices_ut[i] + call_ut <= target_3_ut):
                                                min_diff_ut = abs(put_prices_ut[i] - call_ut)
                                                required_call_ut, required_put_ut = call_ut, put_prices_ut[i]

                                            if call_prices_ut[i] > 0 and (call_prices_ut[i] + put_ut >= target_2_ut) and (abs(call_prices_ut[i] - put_ut) < min_diff_ut) and (call_prices_ut[i] + put_ut <= target_3_ut):
                                                min_diff_ut = abs(call_prices_ut[i] - put_ut)
                                                required_call_ut, required_put_ut = call_prices_ut[i], put_ut

                                        if required_call_ut is not None and required_put_ut is not None:
                                            final_ce_strike = get_strike(ce_list_ut[call_prices_ut.index(required_call_ut)])
                                            final_pe_strike = get_strike(pe_list_ut[put_prices_ut.index(required_put_ut)])

                                        ut_strike = final_pe_strike if sl_future > future_price else final_ce_strike
                            else: # Straddle logic for UT
                                rounded_sl_future = round(sl_future / strike_gap) * strike_gap
                                ce_sl_data = ut_options_now[ut_options_now['scrip'] == f"{int(rounded_sl_future)}CE"]
                                pe_sl_data = ut_options_now[ut_options_now['scrip'] == f"{int(rounded_sl_future)}PE"]

                                if not ce_sl_data.empty and not pe_sl_data.empty:
                                    ce_sl_price = ce_sl_data['close'].iloc[0]
                                    pe_sl_price = pe_sl_data['close'].iloc[0]
                                    syn_sl_future = ce_sl_price - pe_sl_price + rounded_sl_future
                                    round_syn_sl = round(syn_sl_future / strike_gap) * strike_gap

                                    test_ut_strikes = [round_syn_sl, round_syn_sl + strike_gap, round_syn_sl - strike_gap]
                                    min_ut_diff, best_ut_strike = float('inf'), round_syn_sl

                                    for ut_test_strike in test_ut_strikes:
                                        ce_ut_test = ut_options_now[ut_options_now['scrip'] == f"{int(ut_test_strike)}CE"]
                                        pe_ut_test = ut_options_now[ut_options_now['scrip'] == f"{int(ut_test_strike)}PE"]
                                        if not ce_ut_test.empty and not pe_ut_test.empty:
                                            ce_ut_price = ce_ut_test['close'].iloc[0]
                                            pe_ut_price = pe_ut_test['close'].iloc[0]
                                            ut_diff = abs(ce_ut_price - pe_ut_price)
                                            if ut_diff < min_ut_diff:
                                                min_ut_diff, best_ut_strike = ut_diff, ut_test_strike
                                    ut_strike = best_ut_strike
                                else:
                                    ut_strike = rounded_sl_future

                            ut_scrip_suffix = 'PE' if sl_future > future_price else 'CE'
                            ut_scrip = f"{int(ut_strike)}{ut_scrip_suffix}"

                            ut_entry_data = ut_options_now[ut_options_now['scrip'] == ut_scrip]

                            if not ut_entry_data.empty:
                                ut_entry_price = ut_entry_data['close'].iloc[0]
                                ut_open = ut_entry_price
                            else:
                                ut_entry_price = 0
                                ut_open = 0

                            ut_all_data = opt_df[(opt_df['date_time'] > sl_hit_time) &
                                                 (opt_df['date_time'] <= end_dt) &
                                                 (opt_df['scrip'] == ut_scrip)]

                            if not ut_all_data.empty and ut_entry_price > 0:
                                ut_high = ut_all_data['high'].max()
                                ut_low = ut_all_data['low'].min()
                                ut_eod_price = ut_all_data['close'].iloc[-1]
                                ut_sl_level = ut_entry_price * (1 + ut_sl/100)

                                ut_sl_hit_idx = None
                                for ut_idx, ut_row in ut_all_data.iterrows():
                                    if ut_row['high'] >= ut_sl_level:
                                        ut_sl_hit_idx = ut_idx
                                        ut_exit_type = "SL_HIGH"
                                        break
                                    elif ut_row['close'] >= ut_sl_level:
                                        ut_sl_hit_idx = ut_idx
                                        ut_exit_type = "SL_CLOSE"
                                        break

                                ut_sl_flag = ut_sl_hit_idx is not None

                                if ut_sl_flag:
                                    ut_sl_row = ut_all_data.loc[ut_sl_hit_idx]
                                    ut_sl_time = ut_sl_row['date_time'].time()
                                    ut_sl_date = ut_sl_row['date_time'].date()
                                    ut_exit_price = ut_sl_level if ut_exit_type == "SL_HIGH" else ut_sl_row['close']
                                else:
                                    ut_exit_price = ut_eod_price
                                    ut_exit_type = "EOD"
                                    ut_sl_date = exit_date

                                if ut_order_side == 'SELL':
                                    ut_pnl = (ut_entry_price - ut_exit_price) - (ut_entry_price * 0.01)
                                else:
                                    ut_pnl = (ut_exit_price - ut_entry_price) - (ut_entry_price * 0.01)

            except Exception as e:
                print(f"        UT Error: {e}")
                ut_pnl = 0

        if std_sl_flag:
            std_exit_price = sl_level
        else:
            std_exit_price = std_eod_price
            std_exit_type = "EOD"
            sl_hit_date = exit_date

        std_pnl = (std_entry_premium - std_exit_price) - (std_entry_premium * 0.01)

        day_count = actual_entry_dte - actual_exit_dte if (actual_entry_dte and actual_exit_dte) else 0

        return {
            'entry_date': entry_date,
            'exit_date': exit_date,
            'expiry_date': expiry_date,
            'entry_dte': actual_entry_dte,
            'exit_dte': actual_exit_dte,
            'day_count': day_count,
            'entry_time': start_dt.time(),
            'future_price': future_price,
            'ce_strike': f"{best_ce_strike}CE",
            'pe_strike': f"{best_pe_strike}PE",
            'std_entry': std_entry_premium,
            'std_high': std_week_high,
            'std_low': std_week_low,
            'std_close_price': std_eod_price,
            'std_sl_price': sl_level,
            'std_intra_sl_price': intra_sl_level,
            'std_sl_flag': std_sl_flag,
            'std_intra_sl_flag': False,
            'std_sl_date': sl_hit_date,
            'std_sl_time': std_sl_time,
            'std_exit_type': std_exit_type,
            'ut_strike': f"{int(ut_strike)}{ut_scrip[-2:]}" if ut_strike else None,
            'ut_scrip': ut_scrip,
            'ut_open': ut_open,
            'ut_high': ut_high,
            'ut_low': ut_low,
            'ut_close_price': ut_eod_price,
            'ut_sl_price': ut_sl_level,
            'ut_sl_flag': ut_sl_flag,
            'ut_sl_date': ut_sl_date,
            'ut_sl_time': ut_sl_time,
            'ut_exit_type': ut_exit_type,
            'std_pnl': std_pnl,
            'ut_pnl': ut_pnl,
            'total_pnl': std_pnl + ut_pnl
        }

    except Exception as e:
        print(f"        Error in execution: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    fut_dir = r"D:\pickle\Nifty Future"
    opt_dir = r"D:\pickle\Nifty Options"
    params_csv = r"C:\Users\aridh\Downloads\Parameter1.csv"
    dte_csv = r"D:\pickle\DTE.csv"  # Path to your DTE CSV
    output_csv = r"D:\output\Weekly_SUT_Results_DTE.csv"

    strike_gap = 50  # 50 for Nifty, 100 for Bank Nifty
    index_name = 'NIFTY'  # Change to 'banknifty', 'finnifty', etc. as needed

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    process_sut_with_parameters(fut_dir, opt_dir, params_csv, dte_csv, output_csv, strike_gap, index_name)