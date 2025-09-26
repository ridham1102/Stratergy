import os
import pandas as pd
import numpy as np
import datetime
from tqdm import tqdm
import argparse

def process_survivor_with_parameters(fut_dir, opt_dir, params_csv, output_csv):
    """
    Survivor Strategy backtester that takes parameters from a CSV file.
    """
    # Load parameter file
    try:
        params_df = pd.read_csv(params_csv)
        params_df.columns = params_df.columns.str.strip()
        print(f"Loaded {len(params_df)} parameter combinations from {params_csv}")
    except Exception as e:
        print(f"Error loading parameters CSV: {e}")
        return

    # Get file lists
    try:
        fut_files = sorted([os.path.join(fut_dir, f) for f in os.listdir(fut_dir) if f.endswith(".pkl")])
        opt_files = sorted([os.path.join(opt_dir, f) for f in os.listdir(opt_dir) if f.endswith(".pkl")])
        print(f"Found {len(opt_files)} option files and {len(fut_files)} future files")
    except FileNotFoundError as e:
        print(f"Error: Directory not found - {e}. Please check your data paths.")
        return

    all_results = []

    # Process each date
    for opt_file in tqdm(opt_files, desc="Processing Dates"):
        try:
            # Load option and future data
            opt_df = pd.read_pickle(opt_file)
            opt_df['date_time'] = pd.to_datetime(opt_df['date_time'])

            # Find the corresponding future file for the same date
            opt_date_str = os.path.basename(opt_file).split('_')[0]
            matching_fut_files = [f for f in fut_files if opt_date_str in os.path.basename(f)]

            if not matching_fut_files:
                print(f"Warning: No future file found for date {opt_date_str}. Skipping.")
                continue

            fut_df = pd.read_pickle(matching_fut_files[0])
            fut_df['date_time'] = pd.to_datetime(fut_df['date_time'])

            trade_date = opt_df['date_time'].iloc[0].date()

            # Process each parameter combination for the current date
            for param_idx, params in params_df.iterrows():
                # Placeholder for the core strategy execution
                # This will be implemented in the next step
                result = execute_survivor_strategy(opt_df, fut_df, trade_date, params)

                if result:
                    # The result will be a list of trade dicts
                    for trade in result:
                        trade.update({'param_id': param_idx})
                        all_results.append(trade)

        except Exception as e:
            print(f"  Error processing {os.path.basename(opt_file)}: {e}")
            continue

    # Save results if any were generated
    if all_results:
        results_df = pd.DataFrame(all_results)

        # Define column order for the output CSV
        cols_order = [
            'date', 'param_id', 'pe_gap', 'ce_gap', 'pe_symbol_gap', 'ce_symbol_gap',
            'pe_reset_gap', 'ce_reset_gap', 'exit_time',
            'trade_type', 'symbol', 'entry_time', 'exit_time_actual',
            'entry_price', 'exit_price', 'pnl_per_trade'
        ]

        # Ensure all columns exist, fill missing with None
        for col in cols_order:
            if col not in results_df.columns:
                results_df[col] = None

        results_df = results_df[cols_order]

        # Save to CSV
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        results_df.to_csv(output_csv, index=False)
        print(f"\nSaved {len(results_df)} trade results to {output_csv}")

        # --- Summary Statistics ---
        print("\n--- SURVIVOR STRATEGY BACKTEST SUMMARY ---")
        print(f"Total Trades: {len(results_df)}")
        print(f"Total Parameters Sets Tested: {len(params_df)}")
        print(f"Total Days Processed: {results_df['date'].nunique()}")

        param_summary = results_df.groupby('param_id')['pnl_per_trade'].sum().reset_index()
        best_param_id = param_summary.loc[param_summary['pnl_per_trade'].idxmax()]
        best_params = params_df.iloc[int(best_param_id['param_id'])]

        print(f"\nBest Parameter Set (ID {int(best_param_id['param_id'])}):")
        print(f"  Total P&L: {best_param_id['pnl_per_trade']:.2f}")
        print("  Parameters:")
        print(best_params.to_string())

    else:
        print("No results were generated. Please check your data and parameters.")

def execute_survivor_strategy(opt_df, fut_df, trade_date, params):
    """
    Executes the Survivor strategy for a single day with a given set of parameters.

    Args:
        opt_df (pd.DataFrame): DataFrame with historical options data for the day.
        fut_df (pd.DataFrame): DataFrame with historical future data for the day.
        trade_date (datetime.date): The date of the simulation.
        params (pd.Series): A series containing the parameters for this run.

    Returns:
        list: A list of dictionaries, where each dictionary represents a completed trade.
    """

    def _find_nifty_symbol_from_gap(options_at_time, option_type, ltp, symbol_gap, strike_difference=50):
        """Finds the closest option strike based on the gap from the future's price."""
        if options_at_time.empty:
            return None

        # Calculate the target strike price
        target_strike = ltp + (symbol_gap if option_type == 'CE' else -symbol_gap)
        target_strike = round(target_strike / strike_difference) * strike_difference

        # Filter for the correct option type (CE or PE)
        options_now_type = options_at_time[options_at_time['scrip'].str.endswith(option_type)].copy()
        if options_now_type.empty:
            return None

        # Extract strike from scrip name (e.g., '18500CE' -> 18500)
        try:
            options_now_type['strike'] = options_now_type['scrip'].str[:-2].astype(int)
        except (ValueError, TypeError):
            return None # Handle cases where scrip format is unexpected

        # Find the instrument with the strike closest to our target
        options_now_type['strike_diff'] = (options_now_type['strike'] - target_strike).abs()
        best_match = options_now_type.sort_values(by='strike_diff').iloc[0]

        return {'symbol': best_match['scrip'], 'price': best_match['close']}

    # --- Initialization ---
    try:
        exit_time = datetime.datetime.strptime(params['exit_time'], "%H:%M").time()
        start_of_day = datetime.datetime.combine(trade_date, datetime.time(9, 16))
        end_of_day = datetime.datetime.combine(trade_date, exit_time)
    except Exception as e:
        print(f"  Error parsing parameters: {e}")
        return []

    fut_day_df = fut_df[(fut_df['date_time'] >= start_of_day) & (fut_df['date_time'] <= end_of_day)].copy()
    if fut_day_df.empty:
        return []

    initial_price = fut_day_df.iloc[0]['close']
    nifty_pe_last_value = initial_price
    nifty_ce_last_value = initial_price
    pe_reset_gap_flag = 0
    ce_reset_gap_flag = 0

    open_positions = []
    closed_trades = []

    # --- Main Simulation Loop ---
    for _, tick in fut_day_df.iterrows():
        current_price = tick['close']
        current_time = tick['date_time']
        options_at_this_tick = opt_df[opt_df['date_time'] == current_time]

        # --- PE Trade Logic (Market Moves Up) ---
        if current_price > nifty_pe_last_value + params['pe_gap']:
            price_diff = current_price - nifty_pe_last_value
            sell_multiplier = int(price_diff / params['pe_gap'])

            instrument = _find_nifty_symbol_from_gap(options_at_this_tick, "PE", current_price, params['pe_symbol_gap'])
            # Risk Management: Check for minimum price
            if instrument and instrument['price'] >= params.get('min_price_to_sell', 0):
                open_positions.append({
                    'trade_type': 'PE_SELL', 'symbol': instrument['symbol'], 'entry_time': current_time,
                    'entry_price': instrument['price'], 'quantity': 50 # Assuming 1 lot
                })
                nifty_pe_last_value += params['pe_gap'] * sell_multiplier
                pe_reset_gap_flag = 1

        # --- CE Trade Logic (Market Moves Down) ---
        if current_price < nifty_ce_last_value - params['ce_gap']:
            price_diff = nifty_ce_last_value - current_price
            sell_multiplier = int(price_diff / params['ce_gap'])

            instrument = _find_nifty_symbol_from_gap(options_at_this_tick, "CE", current_price, params['ce_symbol_gap'])
            # Risk Management: Check for minimum price
            if instrument and instrument['price'] >= params.get('min_price_to_sell', 0):
                open_positions.append({
                    'trade_type': 'CE_SELL', 'symbol': instrument['symbol'], 'entry_time': current_time,
                    'entry_price': instrument['price'], 'quantity': 50
                })
                nifty_ce_last_value -= params['ce_gap'] * sell_multiplier
                ce_reset_gap_flag = 1

        # --- Reset Logic ---
        if pe_reset_gap_flag and (nifty_pe_last_value - current_price) > params['pe_reset_gap']:
            nifty_pe_last_value = current_price + params['pe_reset_gap']
            pe_reset_gap_flag = 0
        if ce_reset_gap_flag and (current_price - nifty_ce_last_value) > params['ce_reset_gap']:
            nifty_ce_last_value = current_price - params['ce_reset_gap']
            ce_reset_gap_flag = 0

    # --- End of Day: Close all open positions ---
    if open_positions:
        # Find the last available timestamp in opt_df at or before the exit time
        opt_exit_df = opt_df[opt_df['date_time'] <= end_of_day]
        if not opt_exit_df.empty:
            actual_exit_dt = opt_exit_df['date_time'].max()
            opt_at_exit = opt_df[opt_df['date_time'] == actual_exit_dt]

            for pos in open_positions:
                exit_candle = opt_at_exit[opt_at_exit['scrip'] == pos['symbol']]
                if not exit_candle.empty:
                    exit_price = exit_candle.iloc[0]['close']
                    pnl = (pos['entry_price'] - exit_price) * pos['quantity']

                    closed_trades.append({
                        'date': trade_date, **params.to_dict(),
                        'trade_type': pos['trade_type'], 'symbol': pos['symbol'],
                        'entry_time': pos['entry_time'].time(), 'exit_time_actual': actual_exit_dt.time(),
                        'entry_price': pos['entry_price'], 'exit_price': exit_price,
                        'pnl_per_trade': pnl
                    })
    return closed_trades

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Survivor Strategy Backtester")
    parser.add_argument('--fut-dir', required=True, help="Directory containing historical future data (.pkl files)")
    parser.add_argument('--opt-dir', required=True, help="Directory containing historical option data (.pkl files)")
    parser.add_argument('--params-csv', required=True, help="CSV file with strategy parameters to test")
    parser.add_argument('--output-csv', required=True, help="Path to save the backtest results CSV file")

    args = parser.parse_args()

    # --- Create a sample parameter file if it doesn't exist ---
    if not os.path.exists(args.params_csv):
        print(f"Parameter file not found at {args.params_csv}. Creating a sample file.")
        sample_params = pd.DataFrame({
            'pe_gap': [25, 30],
            'ce_gap': [25, 30],
            'pe_symbol_gap': [200, 250],
            'ce_symbol_gap': [200, 250],
            'pe_reset_gap': [50, 60],
            'ce_reset_gap': [50, 60],
            'exit_time': ['15:15', '15:15']
            # Add other Survivor parameters as needed
        })
        os.makedirs(os.path.dirname(args.params_csv), exist_ok=True)
        sample_params.to_csv(args.params_csv, index=False)
        print(f"Sample parameter file created. Please review it before running again.")
    else:
        process_survivor_with_parameters(
            fut_dir=args.fut_dir,
            opt_dir=args.opt_dir,
            params_csv=args.params_csv,
            output_csv=args.output_csv
        )