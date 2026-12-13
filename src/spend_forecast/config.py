"""Column names and default settings.

The raw export is one row per logistics transaction. If your file uses other
column names, change them here instead of editing the rest of the code.
"""

DATE_COL = "Date"
VENDOR_COL = "Carrier_Forwarder"
SPEND_COL = "Total Actual"
MODE_COL = "Mode"
ORIGIN_COL = "Origin_Region"
DEST_COL = "Destination_Region"

# Transport modes kept for the forecast. Air spend is reported in dollars,
# while ocean and ground use other units (containers, weight), so mixing
# them in one series would not make sense. Blank modes are kept because,
# in the source data, they were air shipments with a missing label.
MODES = ("AIR",)
INCLUDE_BLANK_MODE = True

MIN_WEEKS = 60      # minimum weeks of history needed to model a vendor
HORIZON = 20        # weeks to forecast ahead
TEST_WEEKS = 12     # weeks held out for validation
CHANGEPOINT_PRIOR_SCALE = 0.1
TOP_LANES = 3       # lanes per vendor used in the lane experiment

# Weeks start on Monday. Prophet's matching frequency string is "W-MON".
WEEK_FREQ = "W-MON"
