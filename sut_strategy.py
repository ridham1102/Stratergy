import os
import pandas as pd
import numpy as np
import datetime

def process_sut_with_parameters(fut_dir, opt_dir, params_csv, output_csv, strike_gap=50):
    """
    SUT Strategy processor that takes parameters from CSV file
    Parameters CSV should have columns: entry_time, exit_time, sl, intra_sl, ut_sl, start_date, end_date
    """
    # Load parameter file
    try:
        params_df = pd.read_csv(params_csv)
        params_df.columns = params_df.columns.str.strip()

        # Convert date columns to datetime - handle DD-MM-YYYY format
        params_df['start_date'] = pd.to_datetime(params_df['start_date'], format='%d-%m-%Y', errors='coerce')
        params_df['end_date'] = pd.to_datetime(params_df['end_date'], format='%d-%m-%Y', errors='coerce')

        # Check for invalid dates
        invalid_rows = params_df[params_df['start_date'].isna() | params_df['end_date'].isna()]
        if not invalid_rows.empty:
            print(f"Warning: Found {len(invalid_rows)} rows with invalid dates:")
            for idx in invalid_rows.index:
                print(f"  Row {idx}: start_date={params_df.loc[idx, 'start_date']}, end_date={params_df.loc[idx, 'end_date']}")
            print("These rows will be skipped.")
            params_df = params_df.dropna(subset=['start_date', 'end_date'])

        print(f"Loaded {len(params_df)} valid parameter combinations from {params_csv}")
        print("Date ranges found:")
        for idx, row in params_df.iterrows():
            print(f"  Param {idx}: {row['start_date'].strftime('%d-%m-%Y')} to {row['end_date'].strftime('%d-%m-%Y')}")

    except Exception as e:
        print(f"Error loading parameters CSV: {e}")
        return

    # Get file lists
    fut_files = sorted([os.path.join(fut_dir, f) for f in os.listdir(fut_dir) if f.endswith(".pkl")])
    opt_files = sorted([os.path.join(opt_dir, f) for f in os.listdir(opt_dir) if f.endswith(".pkl")])

    print(f"Found {len(opt_files)} option files and {len(fut_files)} future files")

    all_results = []

    # Process each parameter combination
    for param_idx, param_row in params_df.iterrows():
        print(f"\nProcessing Parameter Set {param_idx + 1}/{len(params_df)}")
        print(f"Date Range: {param_row['start_date'].strftime('%d-%m-%Y')} to {param_row['end_date'].strftime('%d-%m-%Y')}")

        try:
            # Parse parameters
            entry_time = datetime.datetime.strptime(str(param_row['entry_time']).strip(), "%H:%M").time()
            exit_time = datetime.datetime.strptime(str(param_row['exit_time']).strip(), "%H:%M").time()
            sl_pct = float(param_row['sl'])
            intra_sl_pct = float(param_row['intra_sl'])
            ut_sl_pct = float(param_row['ut_sl'])
            start_date = param_row['start_date'].date()
            end_date = param_row['end_date'].date()

            print(f"  Entry: {entry_time}, Exit: {exit_time}")
            print(f"  SL: {sl_pct}%, Intra SL: {intra_sl_pct}%, UT SL: {ut_sl_pct}%")

            param_trade_count = 0

            # Filter files within date range
            for file_idx, opt_file in enumerate(opt_files):
                try:
                    # Extract date from filename
                    opt_date_str = os.path.basename(opt_file).split('_')[0]

                    # Try different date formats
                    try:
                        if len(opt_date_str) == 8:  # YYYYMMDD
                            file_date = datetime.datetime.strptime(opt_date_str, '%Y%m%d').date()
                        elif len(opt_date_str) == 10 and '-' in opt_date_str:
                            try:
                                file_date = datetime.datetime.strptime(opt_date_str, '%Y-%m-%d').date()
                            except ValueError:
                                file_date = datetime.datetime.strptime(opt_date_str, '%d-%m-%Y').date()
                        elif len(opt_date_str) == 10 and '/' in opt_date_str:
                            try:
                                file_date = datetime.datetime.strptime(opt_date_str, '%Y/%m/%d').date()
                            except ValueError:
                                file_date = datetime.datetime.strptime(opt_date_str, '%d/%m/%Y').date()
                        else:
                            continue
                    except ValueError:
                        continue

                    # Check if file date is within parameter date range
                    if not (start_date <= file_date <= end_date):
                        continue

                    print(f"    Processing {file_date} ({file_idx+1}/{len(opt_files)})")

                    # Load option and future data
                    opt_df = pd.read_pickle(opt_file)
                    opt_df['date_time'] = pd.to_datetime(opt_df['date_time'])

                    fut_file = [f for f in fut_files if opt_date_str in f]
                    if not fut_file:
                        print(f"      No matching future file found for {opt_date_str}")
                        continue

                    fut_df = pd.read_pickle(fut_file[0])
                    fut_df['date_time'] = pd.to_datetime(fut_df['date_time'])

                    trade_date = file_date
                    start_dt = datetime.datetime.combine(trade_date, entry_time)
                    end_dt = datetime.datetime.combine(trade_date, exit_time)

                    # Execute SUT strategy with these parameters
                    result = execute_sut_strategy(opt_df, fut_df, start_dt, end_dt,
                                                sl_pct, intra_sl_pct, ut_sl_pct, strike_gap)

                    if result:
                        # Add parameter info to result
                        result.update({
                            'param_id': param_idx,
                            'entry_time_param': entry_time,
                            'exit_time_param': exit_time,
                            'sl_pct': sl_pct,
                            'intra_sl_pct': intra_sl_pct,
                            'ut_sl_pct': ut_sl_pct,
                            'param_start_date': start_date,
                            'param_end_date': end_date
                        })
                        all_results.append(result)
                        param_trade_count += 1

                except Exception as e:
                    print(f"      Error processing {os.path.basename(opt_file)}: {e}")
                    continue

            print(f"  Completed Parameter {param_idx}: {param_trade_count} trades executed")

        except Exception as e:
            print(f"  Error with parameter {param_idx}: {e}")
            continue

    # Save results
    if all_results:
        df = pd.DataFrame(all_results)

        # Column order
        cols_order = [
            'date', 'param_id', 'param_start_date', 'param_end_date',
            'entry_time_param', 'exit_time_param',
            'sl_pct', 'intra_sl_pct', 'ut_sl_pct',
            'entry_time', 'future_price', 'ce_strike', 'pe_strike',
            'std_entry', 'std_high', 'std_low', 'std_close_price',
            'std_sl_price', 'std_intra_sl_price',
            'std_sl_flag', 'std_intra_sl_flag', 'std_sl_time',
            'ut_strike', 'ut_scrip', 'ut_open', 'ut_high', 'ut_low', 'ut_close_price',
            'ut_sl_price', 'ut_sl_flag', 'ut_sl_time',
            'std_pnl', 'ut_pnl', 'total_pnl'
        ]

        # Select available columns
        available_cols = [col for col in cols_order if col in df.columns]
        df = df[available_cols].sort_values(['param_id', 'date'])

        df.to_csv(output_csv, index=False)
        print(f"\nSaved {len(all_results)} results to {output_csv}")

        # Summary statistics
        print("\n" + "="*50)
        print("STRATEGY SUMMARY")
        print("="*50)
        print(f"Total Trades: {len(df)}")
        print(f"Total Parameters: {len(params_df)}")
        print(f"Days Processed: {df['date'].nunique()}")
        print(f"Profitable Trades: {(df['total_pnl'] > 0).sum()}/{len(df)} ({(df['total_pnl'] > 0).mean():.2%})")
        print(f"Total P&L: {df['total_pnl'].sum():.2f}")
        print(f"Average P&L per trade: {df['total_pnl'].mean():.2f}")

        # Parameter-wise performance
        print("\n" + "="*50)
        print("PARAMETER-WISE PERFORMANCE")
        print("="*50)

        param_summary = df.groupby('param_id').agg({
            'total_pnl': ['sum', 'mean', 'count'],
            'sl_pct': 'first',
            'intra_sl_pct': 'first',
            'ut_sl_pct': 'first',
            'param_start_date': 'first',
            'param_end_date': 'first'
        }).round(2)

        param_summary.columns = ['total_pnl_sum', 'avg_pnl', 'trades', 'sl_pct',
                               'intra_sl_pct', 'ut_sl_pct', 'start_date', 'end_date']

        # Calculate win rate for each parameter
        win_rates = df.groupby('param_id')['total_pnl'].apply(lambda x: (x > 0).mean()).round(4)
        param_summary['win_rate'] = win_rates

        # Sort by total P&L
        param_summary = param_summary.sort_values('total_pnl_sum', ascending=False)

        print(param_summary.to_string())

        # Best parameter combination
        best_param_id = param_summary['total_pnl_sum'].idxmax()
        best_param = param_summary.loc[best_param_id]

        print(f"\n" + "="*50)
        print("BEST PERFORMING PARAMETER")
        print("="*50)
        print(f"Parameter ID: {best_param_id}")
        print(f"Date Range: {best_param['start_date']} to {best_param['end_date']}")
        print(f"SL: {best_param['sl_pct']}%, Intra SL: {best_param['intra_sl_pct']}%, UT SL: {best_param['ut_sl_pct']}%")
        print(f"Total P&L: {best_param['total_pnl_sum']}")
        print(f"Average P&L: {best_param['avg_pnl']}")
        print(f"Total Trades: {best_param['trades']}")
        print(f"Win Rate: {best_param['win_rate']:.2%}")

    else:
        print("No results generated.")


def execute_sut_strategy(opt_df, fut_df, start_dt, end_dt, sl_pct, intra_sl_pct, ut_sl_pct, strike_gap):
    """
    Execute SUT strategy with given parameters - FULLY CORRECTED VERSION
    """
    try:
        # Get future price at entry
        future_data = fut_df[fut_df['date_time'] == start_dt]
        if future_data.empty:
            return None
        future_price = future_data['close'].iloc[0]

        # Strike selection logic (using proper straddle logic)
        options_now = opt_df[opt_df['date_time'] == start_dt]

        if options_now.empty:
            return None

        rounded_future = round(future_price / strike_gap) * strike_gap

        # Get CE and PE prices at rounded future strike
        ce_round_data = options_now[options_now['scrip'] == f"{int(rounded_future)}CE"]
        pe_round_data = options_now[options_now['scrip'] == f"{int(rounded_future)}PE"]

        if ce_round_data.empty or pe_round_data.empty:
            return None

        ce_round_price = ce_round_data['close'].iloc[0]
        pe_round_price = pe_round_data['close'].iloc[0]

        # Synthetic future calculation
        syn_future = ce_round_price - pe_round_price + rounded_future
        round_syn = round(syn_future / strike_gap) * strike_gap

        # Test 3 strikes around synthetic future
        test_strikes = [round_syn, round_syn + strike_gap, round_syn - strike_gap]
        min_diff, best_strike = float('inf'), round_syn

        for strike in test_strikes:
            ce_test = options_now[options_now['scrip'] == f"{int(strike)}CE"]
            pe_test = options_now[options_now['scrip'] == f"{int(strike)}PE"]

            if not ce_test.empty and not pe_test.empty:
                ce_price = ce_test['close'].iloc[0]
                pe_price = pe_test['close'].iloc[0]
                diff = abs(ce_price - pe_price)
                if diff < min_diff:
                    min_diff, best_strike = diff, strike

        ce_scrip = f"{int(best_strike)}CE"
        pe_scrip = f"{int(best_strike)}PE"

        ce_entry_candle = options_now[options_now['scrip'] == ce_scrip].iloc[0]
        pe_entry_candle = options_now[options_now['scrip'] == pe_scrip].iloc[0]

        std_entry_premium = ce_entry_candle['close'] + pe_entry_candle['close']
        sl_level = std_entry_premium * (1 + sl_pct/100)
        intra_sl_level = std_entry_premium * (1 + intra_sl_pct/100)

        # FIXED: Include entry time candle in day data
        mask = (opt_df['date_time'] >= start_dt) & (opt_df['date_time'] <= end_dt)
        ce_day_data = opt_df[mask & (opt_df['scrip'] == ce_scrip)]
        pe_day_data = opt_df[mask & (opt_df['scrip'] == pe_scrip)]

        if ce_day_data.empty or pe_day_data.empty:
            return None

        merged = pd.merge(ce_day_data[['date_time', 'high', 'low', 'close']],
                          pe_day_data[['date_time', 'high', 'low', 'close']],
                          on='date_time', how='outer', suffixes=('_ce', '_pe'))
        merged = merged.sort_values('date_time').ffill().bfill()

        if merged.empty:
            return None

        # Combined straddle calculations
        merged['combined_high'] = np.maximum(merged['high_ce'] + merged['low_pe'],
                                           merged['low_ce'] + merged['high_pe'])
        merged['combined_low'] = np.minimum(merged['high_ce'] + merged['low_pe'],
                                          merged['low_ce'] + merged['high_pe'])
        merged['combined_close'] = merged['close_ce'] + merged['close_pe']

        std_day_high = merged['combined_high'].max()
        std_day_low = merged['combined_low'].min()
        std_eod_price = merged['combined_close'].iloc[-1]

        # Check SL hits
        sl_hits = merged[merged['combined_high'] >= sl_level]
        intra_sl_hits = merged[merged['combined_high'] >= intra_sl_level]

        std_sl_flag = not sl_hits.empty
        std_intra_sl_flag = not intra_sl_hits.empty

        # Initialize UT variables
        ut_strike, ut_scrip, ut_open, ut_high, ut_low, ut_pnl = None, '', 0, 0, 0, 0
        ut_sl_flag, ut_sl_time, ut_sl_level = False, None, 0
        ut_exit_price, ut_eod_price = 0, 0
        sl_time = None

        if std_sl_flag:
            sl_hit_candle = sl_hits.iloc[0]
            sl_time = sl_hit_candle['date_time']
            std_exit_price = sl_level  # CORRECTED: Exit at SL level when SL hits

            # FULLY CORRECTED: UT leg logic with proper straddle strike selection
            try:
                # Get future price at or BEFORE SL time
                sl_future_data = fut_df[fut_df['date_time'] <= sl_time]

                if not sl_future_data.empty:
                    sl_future = sl_future_data['close'].iloc[-1]
                else:
                    sl_future = future_price

                # Get options data at SL time
                ut_options = opt_df[opt_df['date_time'] >= sl_time]
                if ut_options.empty:
                    return None

                ut_entry_time = ut_options['date_time'].iloc[0]
                ut_options_now = opt_df[opt_df['date_time'] == ut_entry_time]

                if ut_options_now.empty:
                    return None

                # Use straddle logic to find UT strike
                rounded_sl_future = round(sl_future / strike_gap) * strike_gap

                # Get CE and PE prices at rounded SL future strike
                ce_sl_data = ut_options_now[ut_options_now['scrip'] == f"{int(rounded_sl_future)}CE"]
                pe_sl_data = ut_options_now[ut_options_now['scrip'] == f"{int(rounded_sl_future)}PE"]

                if not ce_sl_data.empty and not pe_sl_data.empty:
                    ce_sl_price = ce_sl_data['close'].iloc[0]
                    pe_sl_price = pe_sl_data['close'].iloc[0]

                    # Synthetic future at SL time
                    syn_sl_future = ce_sl_price - pe_sl_price + rounded_sl_future
                    round_syn_sl = round(syn_sl_future / strike_gap) * strike_gap

                    # Test 3 strikes around synthetic future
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

                # Determine direction AFTER finding best strike
                if sl_future > future_price:
                    # Market moved up - sell PE
                    ut_scrip = f"{int(ut_strike)}PE"
                else:
                    # Market moved down - sell CE
                    ut_scrip = f"{int(ut_strike)}CE"

                # Get UT leg data
                ut_all_data = opt_df[(opt_df['date_time'] >= sl_time) &
                                     (opt_df['date_time'] <= end_dt) &
                                     (opt_df['scrip'] == ut_scrip)]

                if not ut_all_data.empty:
                    ut_entry_price = ut_all_data.iloc[0]['close']
                    ut_open = ut_entry_price
                    ut_high = ut_all_data['high'].max()
                    ut_low = ut_all_data['low'].min()
                    ut_sl_level = ut_entry_price * (1 + ut_sl_pct/100)
                    ut_eod_price = ut_all_data['close'].iloc[-1]

                    ut_sl_hits = ut_all_data[ut_all_data['high'] >= ut_sl_level]
                    ut_sl_flag = not ut_sl_hits.empty
                    ut_sl_time = ut_sl_hits['date_time'].min() if ut_sl_flag else None

                    # CORRECTED: Exit at SL level if hit, otherwise EOD
                    if ut_sl_flag:
                        ut_exit_price = ut_sl_level
                    else:
                        ut_exit_price = ut_eod_price

                    ut_pnl = (ut_entry_price - ut_exit_price) - (ut_entry_price * 0.01)

            except Exception as e:
                print(f"      UT leg error: {e}")
                pass
        else:
            std_exit_price = std_eod_price

        std_pnl = (std_entry_premium - std_exit_price) - (std_entry_premium * 0.01)

        return {
            'date': start_dt.date(),
            'entry_time': start_dt.time(),
            'future_price': future_price,
            'ce_strike': int(best_strike),
            'pe_strike': int(best_strike),
            'std_entry': std_entry_premium,
            'std_high': std_day_high,
            'std_low': std_day_low,
            'std_close_price': std_eod_price,
            'std_sl_price': sl_level,
            'std_intra_sl_price': intra_sl_level,
            'std_sl_flag': std_sl_flag,
            'std_intra_sl_flag': std_intra_sl_flag,
            'std_sl_time': sl_time.time() if sl_time else None,
            'ut_strike': ut_strike,
            'ut_scrip': ut_scrip,
            'ut_open': ut_open,
            'ut_high': ut_high,
            'ut_low': ut_low,
            'ut_close_price': ut_eod_price,
            'ut_sl_price': ut_sl_level,
            'ut_sl_flag': ut_sl_flag,
            'ut_sl_time': ut_sl_time.time() if ut_sl_time else None,
            'std_pnl': std_pnl,
            'ut_pnl': ut_pnl,
            'total_pnl': std_pnl + ut_pnl
        }

    except Exception as e:
        print(f"      Strategy execution error: {e}")
        return None


if __name__ == "__main__":
    # Input paths
    fut_dir = r"D:\pickle\nifty 2024 future"
    opt_dir = r"D:\pickle\nifty 2024 option"
    params_csv = r"C:\Users\aridh\Downloads\Parameter_B120_MetaData.csv"
    output_csv = r"D:\output\SUT_Parameter_Results2024_CORRECTED.csv"

    # For Bank Nifty, change strike_gap to 100
    strike_gap = 50  # 50 for Nifty, 100 for Bank Nifty

    # Create output directory
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # Process SUT strategy with parameters
    process_sut_with_parameters(fut_dir, opt_dir, params_csv, output_csv, strike_gap)