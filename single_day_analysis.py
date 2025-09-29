import pandas as pd
import numpy as np
import datetime

# 1. --- Define Your Parameters ---
sl_percent = 20
intra_sl_percent = 20  # Define the intra_sl for the single-day test
ut_sl_percent = 50
print(f"--- Parameters ---")
print(f"Straddle SL: {sl_percent}%")
print(f"Intra SL: {intra_sl_percent}%")
print(f"Undertaker SL: {ut_sl_percent}%\n")


# 2. --- Define the Full SUT Logic Function with INTRA SL---
def execute_sut_for_day(option_df, fut_df, ce_scrip, pe_scrip, entry_dt, exit_dt, sl_pct, intra_sl_pct, ut_sl_pct):
    """
    Executes the full SUT strategy for a single day, including intra_sl logic,
    and prints a step-by-step log.
    """
    try:
        # --- Entry Details ---
        print("--- Entry Details ---")
        options_now = option_df[option_df['date_time'] == entry_dt]
        future_now = fut_df[fut_df['date_time'] == entry_dt]

        entry_ce_price = options_now[options_now['scrip'] == ce_scrip]['close'].iloc[0]
        entry_pe_price = options_now[options_now['scrip'] == pe_scrip]['close'].iloc[0]
        entry_premium = entry_ce_price + entry_pe_price
        initial_future_price = future_now['close'].iloc[0]

        print(f"Entry Time: {entry_dt}")
        print(f"Straddle: {ce_scrip} & {pe_scrip}")
        print(f"Initial Future Price: {initial_future_price}")
        print(f"Entry Premium: {entry_premium:.2f} (CE: {entry_ce_price} + PE: {entry_pe_price})\n")

        # --- Stop-Loss Calculation ---
        print("--- Stop-Loss Check ---")
        sl_level = entry_premium * (1 + sl_pct / 100)
        intra_sl_level = entry_premium * (1 + intra_sl_pct / 100)
        print(f"Main SL Price Level Set at: {sl_level:.2f}")
        print(f"Intra SL Price Level Set at: {intra_sl_level:.2f}\n")

        # Prepare Day's Data
        mask = (option_df['date_time'] >= entry_dt) & (option_df['date_time'] <= exit_dt)
        ce_day_data = option_df[mask & (option_df['scrip'] == ce_scrip)]
        pe_day_data = option_df[mask & (option_df['scrip'] == pe_scrip)]

        merged = pd.merge(
            ce_day_data[['date_time', 'high', 'low', 'close']],
            pe_day_data[['date_time', 'high', 'low', 'close']],
            on='date_time',
            suffixes=('_ce', '_pe')
        )

        merged['combined_high'] = np.maximum(merged['high_ce'] + merged['low_pe'], merged['low_ce'] + merged['high_pe'])
        merged['combined_close'] = merged['close_ce'] + merged['close_pe']
        std_eod_price = merged['combined_close'].iloc[-1]

        # Check for both SL types
        sl_hits = merged[merged['combined_high'] >= sl_level]
        intra_sl_hits = merged[merged['combined_high'] >= intra_sl_level]

        std_sl_flag = not sl_hits.empty
        std_intra_sl_flag = not intra_sl_hits.empty
        is_sl_triggered = std_sl_flag or std_intra_sl_flag

        ut_pnl = 0

        if is_sl_triggered:
            # Determine which SL was hit first
            sl_hit_time = sl_hits['date_time'].min() if std_sl_flag else pd.Timestamp.max
            intra_sl_hit_time = intra_sl_hits['date_time'].min() if std_intra_sl_flag else pd.Timestamp.max

            if sl_hit_time <= intra_sl_hit_time:
                sl_time = sl_hit_time
                std_exit_price = sl_level
                print(f"!!! Main Straddle SL HIT at {sl_time} !!!")
            else:
                sl_time = intra_sl_hit_time
                std_exit_price = intra_sl_level
                print(f"!!! Intra Straddle SL HIT at {sl_time} !!!")

            std_pnl = entry_premium - std_exit_price
            print(f"Straddle Exit Price: {std_exit_price:.2f} (SL Level)")
            print(f"Straddle P&L: {std_pnl:.2f}\n")

            # --- Undertaker Leg ---
            print("--- Undertaker Leg Initiated ---")
            sl_future_price = fut_df[fut_df['date_time'] >= sl_time]['close'].iloc[0]

            # This part needs the 'best_strike' logic from the main script.
            # For a standalone script, you might need to hardcode it or pass it.
            # Assuming 'best_strike' is available globally for this example.
            # A better implementation would pass it as an argument.
            try:
                best_strike
            except NameError:
                print("Warning: 'best_strike' not defined. UT leg may fail. Setting a placeholder.")
                best_strike = int(ce_scrip[:-2])


            if sl_future_price > initial_future_price:
                ut_scrip = f"{int(best_strike)}PE"
                print(f"Market moved UP. Selling UT Scrip: {ut_scrip}")
            else:
                ut_scrip = f"{int(best_strike)}CE"
                print(f"Market moved DOWN. Selling UT Scrip: {ut_scrip}")

            ut_options_now = option_df[option_df['date_time'] == sl_time]
            ut_entry_price = ut_options_now[ut_options_now['scrip'] == ut_scrip]['close'].iloc[0]
            ut_sl_level = ut_entry_price * (1 + ut_sl_pct / 100)

            print(f"UT Entry Time: {sl_time}")
            print(f"UT Entry Price: {ut_entry_price:.2f}")
            print(f"UT SL Level Set at: {ut_sl_level:.2f}")

            ut_all_data = option_df[(option_df['date_time'] >= sl_time) & (option_df['date_time'] <= exit_dt) & (option_df['scrip'] == ut_scrip)]
            ut_sl_hits = ut_all_data[ut_all_data['high'] >= ut_sl_level]

            if not ut_sl_hits.empty:
                ut_sl_time = ut_sl_hits['date_time'].min()
                ut_exit_price = ut_sl_level
                print(f"!!! UT SL HIT at {ut_sl_time} !!!")
                print(f"UT Exit Price: {ut_exit_price:.2f} (SL Level)")
            else:
                ut_exit_price = ut_all_data['close'].iloc[-1]
                print(f"UT Exited at EOD: {exit_dt}")
                print(f"UT Exit Price: {ut_exit_price:.2f}")

            ut_pnl = ut_entry_price - ut_exit_price
            print(f"UT P&L: {ut_pnl:.2f}\n")
        else:
            std_exit_price = std_eod_price
            std_pnl = entry_premium - std_exit_price
            print(f"--- No SL Hit ---")
            print(f"Straddle Exited at EOD: {exit_dt}")
            print(f"Straddle Exit Price: {std_exit_price:.2f}")
            print(f"Straddle P&L: {std_pnl:.2f}\n")

        # --- Final P&L Summary ---
        print("--- Final P&L Summary ---")
        total_pnl = std_pnl + ut_pnl
        print(f"Total P&L for the Day: {total_pnl:.2f}")

    except Exception as e:
        print(f"An error occurred during execution: {e}")

# This is a placeholder for where you would load your data and define the variables
# before calling the function.
if __name__ == '__main__':
    # --- Instructions for User ---
    print("--- Setup Instructions ---")
    print("1. Place your single-day option pickle file in the same directory as this script.")
    print("2. Place your single-day future pickle file in the same directory.")
    print("3. Update the file names, scrips, and times below.")
    print("4. Run the script.\n")

    # --- User-defined variables ---
    # TODO: Update these values before running
    option_file = 'YOUR_OPTION_DATA.pkl'  # e.g., '2024-01-01_options.pkl'
    future_file = 'YOUR_FUTURE_DATA.pkl'  # e.g., '2024-01-01_futures.pkl'

    # You need to determine the best strike and scrips before running this.
    # This might come from running the main script in a debug mode for that day.
    best_strike = 22900  # Example value
    best_ce_scrip = f"{best_strike}CE"
    best_pe_scrip = f"{best_strike}PE"

    entry_time_str = '09:45:00'
    exit_time_str = '15:15:00'
    trade_date_str = '2024-05-22' # Example date

    # --- Data Loading and Execution ---
    try:
        # Load data
        option = pd.read_pickle(option_file)
        future = pd.read_pickle(future_file)

        # Convert date_time columns
        option['date_time'] = pd.to_datetime(option['date_time'])
        future['date_time'] = pd.to_datetime(future['date_time'])

        # Create datetime objects
        trade_date = datetime.datetime.strptime(trade_date_str, '%Y-%m-%d').date()
        start_dt = datetime.datetime.combine(trade_date, datetime.datetime.strptime(entry_time_str, '%H:%M:%S').time())
        end_dt = datetime.datetime.combine(trade_date, datetime.datetime.strptime(exit_time_str, '%H:%M:%S').time())

        print(f"--- Running Analysis for {trade_date_str} ---")

        # 3. --- Run the SUT Logic for the Day ---
        execute_sut_for_day(
            option_df=option,
            fut_df=future,
            ce_scrip=best_ce_scrip,
            pe_scrip=best_pe_scrip,
            entry_dt=start_dt,
            exit_dt=end_dt,
            sl_pct=sl_percent,
            intra_sl_pct=intra_sl_percent,
            ut_sl_pct=ut_sl_percent
        )

    except FileNotFoundError:
        print(f"Error: Make sure '{option_file}' and '{future_file}' are in the correct directory.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")