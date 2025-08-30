#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import math

def assign_lasttrs_from_previous_groups(df, period):
    last_firsttr_per_group = df.groupby('group_num')['TR'].last()

    group_lasttrs_map = {}
    group_nums_sorted = sorted(last_firsttr_per_group.index)

    for i, group_num in enumerate(group_nums_sorted):
        prev_group_nums = group_nums_sorted[max(0, i - period):i]
        last_trs = [round(last_firsttr_per_group[g], 2) for g in prev_group_nums]
        group_lasttrs_map[group_num] = last_trs

    df['LastTRS'] = df['group_num'].map(group_lasttrs_map)

    return df

def calculate_supertrend(df, period, multipliers):
    df1 = df.copy()
    
    prev_bar = df1['Prev_Bar'].fillna(-1).astype(int).values  

    close_dict = df1['Close'].to_dict()
    df1['Prev_Close'] = df1['Prev_Bar'].map(lambda x: close_dict.get(int(x), np.nan) if not np.isnan(x) else np.nan)
    df1['High_Low'] = df1['High'] - df1['Low']
    df1['High_PrevClose'] = np.absolute(df1['High'] - df1['Prev_Close'])
    df1['Low_PrevClose'] = np.absolute(df1['Low'] - df1['Prev_Close'])
    df1['TR'] = np.maximum(df1['High_Low'], df1['High_PrevClose'], df1['Low_PrevClose'])
    tr_dict = df1['TR'].to_dict()
    df1['PrevTR'] = df1['Prev_Bar'].map(lambda x: tr_dict.get(int(x), np.nan) if not np.isnan(x) else np.nan)

    last_tr_per_group = df1.groupby('group_num')['TR'].last()
    df1['FirstTR'] = df1['group_num'].map(lambda x: last_tr_per_group.get(x - period, np.nan))
    df1['FirstTR'] = df1['FirstTR'].fillna(0)

    df1 = assign_lasttrs_from_previous_groups(df1, period=period)

    df1['SumFirstTR'] = df1['FirstTR'].where(df1['group_num'] != df1['group_num'].shift(1)).cumsum()
    df1['SumFirstTR'] = df1['SumFirstTR'].ffill()
    df1['initial_SumTR'] = df1['PrevTR'].where(df1['group_num'] != df1['group_num'].shift(1)).cumsum() - df1['SumFirstTR']
    df1['initial_SumTR'] = df1['initial_SumTR'].ffill()
    df1['SumTR'] = df1['initial_SumTR'] + df1['TR']
    df1['ATR'] = np.where(df1['group_num'] < period+2, df1['SumTR']/(df1['group_num']-2),df1['SumTR']/period)
    for multiplier in multipliers:
        df1[f'Lower_Band{multiplier}'] = (df1['High']+df1['Low'])/2 - multiplier*df1['ATR']
        lower_band_dict = df1[f'Lower_Band{multiplier}'].to_dict()
        df1[f'Prev_Lower_Band{multiplier}'] = df1['Prev_Bar'].map(lambda x: lower_band_dict.get(int(x), np.nan) if not np.isnan(x) else np.nan)
        df1[f'Upper_Band{multiplier}'] = (df1['High']+df1['Low'])/2 + multiplier*df1['ATR']
        upper_band_dict = df1[f'Upper_Band{multiplier}'].to_dict()
        df1[f'Prev_Upper_Band{multiplier}'] = df1['Prev_Bar'].map(lambda x: upper_band_dict.get(int(x), np.nan) if not np.isnan(x) else np.nan)
        df1[f'TrendST{multiplier}'] = np.where(df1['Close'] > df1[f'Upper_Band{multiplier}'].shift(1), 1, np.nan)
        df1[f'TrendST{multiplier}'] = np.where(df1['Close'] < df1[f'Lower_Band{multiplier}'].shift(1), -1, df1[f'TrendST{multiplier}'])
        df1[f'TrendST{multiplier}'] = df1[f'TrendST{multiplier}'].ffill()
        df1[f'Lower_Band{multiplier}'] = np.where((df1[f'TrendST{multiplier}'] == 1) & (df1[f'Lower_Band{multiplier}'] < df1[f'Prev_Lower_Band{multiplier}']), df1[f'Prev_Lower_Band{multiplier}'], df1[f'Lower_Band{multiplier}'])
        df1[f'Upper_Band{multiplier}'] = np.where((df1[f'TrendST{multiplier}'] == -1) & (df1[f'Upper_Band{multiplier}'] > df1[f'Prev_Upper_Band{multiplier}']), df1[f'Prev_Upper_Band{multiplier}'], df1[f'Upper_Band{multiplier}'])
        df1[f'Supertrend{multiplier}'] = np.where((df1[f'TrendST{multiplier}'] == 1), df1[f'Lower_Band{multiplier}'], np.nan)
        df1[f'Supertrend{multiplier}'] = np.where((df1[f'TrendST{multiplier}'] == -1), df1[f'Upper_Band{multiplier}'], df1[f'Supertrend{multiplier}'])

    df1.drop(columns=['High_Low', 'High_PrevClose', 'Low_PrevClose', 'PrevTR', 'SumFirstTR', 'ATR'], inplace=True)

    return df1

def calculate_SAR(df, af_initial, af_increment, af_maximum, j):
    df1 = df.copy()
    
    high, low, close, session, session_exists = df1['High'].values, df1['Low'].values, df1['Close'].values, df1['Session'].values, df1['SessionBar'].values 
    EP, AF, new_trend, up_trend, prev_sar, prev_low, prev_high, AF, sar, TrendSAR = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    
    prev_bar = df1['Prev_Bar'].fillna(-1).astype(int).values  

    uptrend = False
    newtrend = False
    current_AF = af_initial
    current_EP = 0

    for i in range(len(df1)):
        if i != 0:
            newtrend = False
            if uptrend:
                if session_exists[i] == True:
                    if high[i] < low[prev_bar[i]]:
                        sar[i] = low[prev_bar[i]] - 0.75*(low[prev_bar[i]] - high[i])
                    elif low[i] > high[prev_bar[i]]:
                        sar[i] = high[prev_bar[i]] + 0.75*(low[i] - high[prev_bar[i]])
                    else:
                        sar[i] = sar[i-1]
                else:
                    sar[i] = sar[prev_bar[i]] + current_AF * (current_EP - sar[prev_bar[i]])
                    sar[i] = min(sar[i], low[i], low[prev_bar[i]])
                if high[i] > current_EP:
                    current_EP = high[i]
                    current_AF = min(current_AF + af_increment, af_maximum)
                if close[i] <= sar[i]:
                    uptrend = False
                    newtrend = True
                    sar[i] = current_EP
                    current_EP = min(low[i], low[prev_bar[i]])
                    current_AF = af_initial
            else:
                if session_exists[i] == True:
                    if high[i] < low[prev_bar[i]]:
                        sar[i] = low[prev_bar[i]] - 0.75*(low[prev_bar[i]] - high[i])
                    elif low[i] > high[prev_bar[i]]:
                        sar[i] = high[prev_bar[i]] + 0.75*(low[i] - high[prev_bar[i]])
                    else:
                        if i == 1:
                            sar[i] = low[prev_bar[i]]
                        else:
                            sar[i] = sar[i-1]
                else:
                    sar[i] = sar[prev_bar[i]] - current_AF * (sar[prev_bar[i]] - current_EP)
                    sar[i] = max(sar[i], high[prev_bar[i]], high[i])
                if low[i] < current_EP:
                    current_EP = low[i]
                    current_AF = min(current_AF + af_increment, af_maximum)
                if close[i] >= sar[i]:
                    uptrend = True
                    newtrend = True
                    if i != 1:
                        sar[i] = current_EP
                    current_EP = max(high[i], high[prev_bar[i]])
                    current_AF = af_initial

            TrendSAR[i] = 1 if uptrend else -1
            EP[i] = current_EP
            AF[i] = current_AF
            new_trend[i] = newtrend
            up_trend[i] = uptrend
            if prev_bar[i] != -1:
                prev_sar[i] = sar[prev_bar[i]]
                prev_low[i] = low[prev_bar[i]]
                prev_high[i] = high[prev_bar[i]]
            AF[i] = current_AF
    
    df1['PrevLow'] = prev_low
    df1['PrevHigh'] = prev_high
    df1[f'Newtrend{j}'] = new_trend
    df1[f'Uptrend{j}'] = up_trend
    df1[f'PrevSAR{j}'] = prev_sar
    df1[f'AF{j}'] = AF
    df1[f'EP{j}'] = EP
    df1[f'SAR{j}'] = sar.round(2)
    df1[f'TrendSAR{j}'] = TrendSAR

    return df1

def calculate_Trend_Director(df, length, smoothing_type, j):
    df1 = df.copy()
    
    prev_bar = df1['Prev_Bar'].fillna(-1).astype(int).values  
    
    open_price, high_price, low_price, close_price = df1['Open'].values, df1['High'].values, df1['Low'].values, df1['Close'].values
    group_num = df1['GroupNum'].values
    sumOpen, vxmaOpen, sumHigh, vxmaHigh, sumLow, vxmaLow, sumClose, vxmaClose = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    maOpen, maHigh, maLow, maClose = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    haOpen, haHigh, haLow, haClose = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    signalClose, signalOpen = np.zeros(len(df1)), np.zeros(len(df1))
    prev_open, prev_haClose, prev_haOpen = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    prev_prev_haClose, prev_prev_haOpen = np.zeros(len(df1)), np.zeros(len(df1))
    prev_sumOpen, prev_sumHigh, prev_sumLow = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    prev_sumClose, prev_vxmaOpen, prev_vxmaHigh = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    prev_vxmaLow, prev_vxmaClose = np.zeros(len(df1)), np.zeros(len(df1))
    date_values, prev_date = df1['Date'].values, np.empty(len(df1), dtype=object)

    for i in range(len(df)):
        if smoothing_type == 1:
            if prev_bar[i] != -1:
                maOpen[i] = (open_price[i] + open_price[prev_bar[i]])/2
                maHigh[i] = (high_price[i] + high_price[prev_bar[i]])/2
                maLow[i] = (low_price[i] + low_price[prev_bar[i]])/2
                maClose[i] = (close_price[i] + close_price[prev_bar[i]])/2
                
                haClose[i] = (maOpen[i] + maHigh[i] + maLow[i] + maClose[i])/4
                haOpen[i] = (haClose[prev_bar[i]] + haOpen[prev_bar[i]])/2
                haHigh[i] = max(maHigh[i], haOpen[i], haClose[i])
                haLow[i] = min(maLow[i], haOpen[i], haClose[i])
                
                if length == 1:
                    signalOpen[i] = haOpen[i]
                    signalClose[i] = haClose[i]
                elif length == 2:
                    signalOpen[i] = (haOpen[i] + haOpen[prev_bar[i]])/2
                    signalClose[i] = (haClose[i] + haClose[prev_bar[i]])/2
                elif length == 3:
                    signalOpen[i] = (haOpen[i] + haOpen[prev_bar[i]] + haOpen[prev_bar[prev_bar[i]]])/3
                    signalClose[i] = (haClose[i] + haClose[prev_bar[i]] + haClose[prev_bar[prev_bar[i]]])/3
        else:
            if prev_bar[i] != -1:
                if group_num[i] == 2:
                    sumOpen[i] = (open_price[i] + open_price[prev_bar[i]])
                    sumHigh[i] = (high_price[i] + high_price[prev_bar[i]])
                    sumLow[i] = (low_price[i] + low_price[prev_bar[i]])
                    sumClose[i] = (close_price[i] + close_price[prev_bar[i]])
                    vxmaOpen[i] = sumOpen[i]/2
                    vxmaHigh[i] = sumHigh[i]/2
                    vxmaLow[i] = sumLow[i]/2
                    vxmaClose[i] = sumClose[i]/2
                    
                    maOpen[i] = (sumOpen[i] - vxmaOpen[i] + open_price[i])/2
                    maHigh[i] = (sumHigh[i] - vxmaHigh[i] + high_price[i])/2
                    maLow[i] = (sumLow[i] - vxmaLow[i] + low_price[i])/2
                    maClose[i] = (sumClose[i] - vxmaClose[i] + close_price[i])/2
                    
                    sumOpen[i] = sumOpen[i] - vxmaOpen[i] + open_price[i]
                    sumHigh[i] = sumHigh[i] - vxmaHigh[i] + high_price[i]
                    sumLow[i] = sumLow[i] - vxmaLow[i] + low_price[i]
                    sumClose[i] = sumClose[i] - vxmaClose[i] + close_price[i]
                    vxmaOpen[i] = (sumOpen[i] - vxmaOpen[i] + open_price[i])/2
                    vxmaHigh[i] = (sumHigh[i] - vxmaHigh[i] + high_price[i])/2
                    vxmaLow[i] = (sumLow[i] - vxmaLow[i] + low_price[i])/2
                    vxmaClose[i] = (sumClose[i] - vxmaClose[i] + close_price[i])/2
                else:
                    maOpen[i] = (sumOpen[prev_bar[i]] - vxmaOpen[prev_bar[i]] + open_price[i])/2
                    maHigh[i] = (sumHigh[prev_bar[i]] - vxmaHigh[prev_bar[i]] + high_price[i])/2
                    maLow[i] = (sumLow[prev_bar[i]] - vxmaLow[prev_bar[i]] + low_price[i])/2
                    maClose[i] = (sumClose[prev_bar[i]] - vxmaClose[prev_bar[i]] + close_price[i])/2
                    
                    sumOpen[i] = sumOpen[prev_bar[i]] - vxmaOpen[prev_bar[i]] + open_price[i]
                    sumHigh[i] = sumHigh[prev_bar[i]] - vxmaHigh[prev_bar[i]] + high_price[i]
                    sumLow[i] = sumLow[prev_bar[i]] - vxmaLow[prev_bar[i]] + low_price[i]
                    sumClose[i] = sumClose[prev_bar[i]] - vxmaClose[prev_bar[i]] + close_price[i]
                    vxmaOpen[i] = (sumOpen[i] - vxmaOpen[prev_bar[i]] + open_price[i])/2
                    vxmaHigh[i] = (sumHigh[i] - vxmaHigh[prev_bar[i]] + high_price[i])/2
                    vxmaLow[i] = (sumLow[i] - vxmaLow[prev_bar[i]] + low_price[i])/2
                    vxmaClose[i] = (sumClose[i] - vxmaClose[prev_bar[i]] + close_price[i])/2
                
                haClose[i] = (maOpen[i] + maHigh[i] + maLow[i] + maClose[i])/4
                haOpen[i] = (haClose[prev_bar[i]] + haOpen[prev_bar[i]])/2
                haHigh[i] = max(maHigh[i], haOpen[i], haClose[i])
                haLow[i] = min(maLow[i], haOpen[i], haClose[i])
               
                if length == 1:
                    signalOpen[i] = haOpen[i]
                    signalClose[i] = haClose[i]
                elif length == 2:
                    if prev_bar[i] != -1:
                        signalOpen[i] = (haOpen[i] + haOpen[prev_bar[i]])/2
                        signalClose[i] = (haClose[i] + haClose[prev_bar[i]])/2
                elif length == 3:
                    if prev_bar[prev_bar[i]] != -1:
                        signalOpen[i] = (haOpen[i] + haOpen[prev_bar[i]] + haOpen[prev_bar[prev_bar[i]]])/3
                        signalClose[i] = (haClose[i] + haClose[prev_bar[i]] + haClose[prev_bar[prev_bar[i]]])/3
        
        if prev_bar[i] != -1:
            prev_date[i] = date_values[prev_bar[i]]
            prev_open[i] = open_price[prev_bar[i]]
            prev_haClose[i] = haClose[prev_bar[i]]
            prev_haOpen[i] = haOpen[prev_bar[i]]
            prev_prev_haClose[i] = haClose[prev_bar[prev_bar[i]]]
            prev_prev_haOpen[i] = haOpen[prev_bar[prev_bar[i]]]
            prev_sumOpen[i] = sumOpen[prev_bar[i]]
            prev_sumHigh[i] = sumHigh[prev_bar[i]]
            prev_sumLow[i] = sumLow[prev_bar[i]]
            prev_sumClose[i] = sumClose[prev_bar[i]]
            prev_vxmaOpen[i] = vxmaOpen[prev_bar[i]]
            prev_vxmaHigh[i] = vxmaHigh[prev_bar[i]]
            prev_vxmaLow[i] = vxmaLow[prev_bar[i]]
            prev_vxmaClose[i] = vxmaClose[prev_bar[i]]
        
    df1['PrevOpen'] = prev_open
    df1[f'haOpen{j}'] = haOpen
    df1[f'haClose{j}'] = haClose
    df1[f'PrevhaClose{j}'] = prev_haClose
    df1[f'PrevhaOpen{j}'] = prev_haOpen
    df1[f'PrevPrevhaClose{j}'] = prev_prev_haClose
    df1[f'PrevPrevhaOpen{j}'] = prev_prev_haOpen
    df1['sumOpen'] = sumOpen
    df1['sumHigh'] = sumHigh
    df1['sumLow'] = sumLow
    df1['sumClose'] = sumClose
    df1['vxmaOpen'] = vxmaOpen
    df1['vxmaHigh'] = vxmaHigh
    df1['vxmaLow'] = vxmaLow
    df1['vxmaClose'] = vxmaClose
    df1['prev_sumOpen'] = prev_sumOpen
    df1['prev_sumHigh'] = prev_sumHigh
    df1['prev_sumLow'] = prev_sumLow
    df1['prev_sumClose'] = prev_sumClose
    df1['prev_vxmaOpen'] = prev_vxmaOpen
    df1['prev_vxmaHigh'] = prev_vxmaHigh
    df1['prev_vxmaLow'] = prev_vxmaLow
    df1['prev_vxmaClose'] = prev_vxmaClose
    df1[f'SignalOpen{j}'] = signalOpen
    df1[f'SignalClose{j}'] = signalClose
    df1[f'TrendTD{j}'] = np.where(df1[f'SignalClose{j}'] >= df1[f'SignalOpen{j}'], 1, -1)
    df1[f'TrendTD{j}'] = np.where(df1[f'TrendTD{j}'] == 0, np.nan, df1[f'TrendTD{j}'])
#    df1[f'TradeTD{j}'] = np.where((df1[f'TrendTD{j}'] > 0) & (df1[f'TrendTD{j}'].shift(1) < 0), df1['Close'], np.nan)
#    df1[f'TradeTD{j}'] = np.where((df1[f'TrendTD{j}'] < 0) & (df1[f'TrendTD{j}'].shift(1) > 0), df1['Close'] * -1, df1[f'TradeTD{j}'])
    df1[f'Prev_Date'] = prev_date
    
    return df1

def calculate_LSTM(df):
    df1 = df.copy()

    date, time, high, low, close = df1['Date'].values, df1['Time'].values, df1['High'].values, df1['Low'].values, df1['Close'].values
    prev_bar, group, session, sessionBar = df1['Prev_Bar'].values, df1['GroupNum'].values, df1['Session'].values, df1['SessionBar'].values

    LTMHH1_array, LTMLL1_array, LTMHH2_array, LTMLL2_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    STMHH1_array, STMLL1_array, STMHH2_array, STMLL2_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1Cycle, LTM2Cycle, STM1Cycle, STM2Cycle = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1Range, LTM2Range, STM1Range, STM2Range = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1CycleMin_array, LTM1CycleMax_array, LTM2CycleMin_array, LTM2CycleMax_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    STM1CycleMin_array, STM1CycleMax_array, STM2CycleMin_array, STM2CycleMax_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1Norm_array, LTM2Norm_array, STM1Norm_array, STM2Norm_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)

    LTMHH1, LTMLL1, LTMHH2, LTMLL2 = None, None, None, None
    STMHH1, STMLL1, STMHH2, STMLL2 = None, None, None, None
    LTM1_active, LTM2_active, STM1_active, STM2_active = False, False, False, False
    LTM1_active_array, LTM2_active_array, STM1_active_array, STM2_active_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1Cycle_min, LTM1Cycle_max, LTM2Cycle_min, LTM2Cycle_max, STM1Cycle_min, STM1Cycle_max, STM2Cycle_min, STM2Cycle_max = np.inf, 0, np.inf, 0, np.inf, 0, np.inf, 0

    min_LTMLL1, max_LTMHH1, min_LTMLL1_index, max_LTMHH1_index = np.inf, 0, None, None

    LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
    LTM1LTM2_switch_array, LTM1STM1_switch_array, LTM1STM2_switch_array, LTM2STM1_switch_array, LTM2STM2_switch_array, STM1STM2_switch_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)

    prev_high, prev_low, prev_LTM1Cycle, prev_LTM1Range = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    prev_LTM2Cycle, prev_LTM2Range, prev_STM1Cycle, prev_STM1Range = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    prev_STM2Cycle, prev_STM2Range = np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    
    LTM1Pos, LTM2Pos, STM1Pos, STM2Pos = None, None, None, None
    LTM1Position, LTM2Position, STM1Position, STM2Position = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1Qty, LTM2Qty, STM1Qty, STM2Qty = None, None, None, None
    LTM1QTY, LTM2QTY, STM1QTY, STM2QTY = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    LTM1PnL, LTM2PnL, STM1PnL, STM2PnL = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    
    double_last_LTM1Cycle, double_last_LTM2Cycle, double_last_STM1Cycle, double_last_STM2Cycle = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)
    min_LTMLL1_array, max_LTMHH1_array, min_LTMLL1_index_array, max_LTMHH1_index_array = np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan), np.full(len(df1), np.nan)

    for i in range(len(df1)):
        ## Dealing with First Bar of the Day
        # Here, we only initialize the Long Term Memory Cycle 1
        if session[i] == 0:
            LTMHH1, LTMLL1, LTM1Cycle[i], LTM1Range[i], LTM1Pos, LTM1Position[i], LTM1QTY[i] = None, None, np.nan, np.nan, None, np.nan, np.nan
            LTMHH2, LTMLL2, LTM2Cycle[i], LTM2Range[i], LTM2Pos, LTM2Position[i], LTM2QTY[i]  = None, None, np.nan, np.nan, None, np.nan, np.nan
            STMHH1, STMLL1, STM1Cycle[i], STM1Range[i], STM1Pos, STM1Position[i], STM1QTY[i]  = None, None, np.nan, np.nan, None, np.nan, np.nan
            STMHH2, STMLL2, STM2Cycle[i], STM2Range[i], STM2Pos, STM2Position[i], STM2QTY[i]  = None, None, np.nan, np.nan, None, np.nan, np.nan

        if sessionBar[i] == True:
            if LTMHH1 is None:
                LTMHH1 = high[i]
            if LTMLL1 is None:
                LTMLL1 = low[i]
            if high[i] >= LTMHH1:
                LTMHH1 = high[i]
            if low[i] <= LTMLL1:
                LTMLL1 = low[i]
            LTM1Cycle[i] = 0
            LTM1Range[i] = LTMHH1 - LTMLL1
            LTM1_active, LTM2_active, STM1_active, STM2_active = True, False, False, False
            LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
            min_LTMLL1, max_LTMHH1 = np.inf, 0
        else:
            # Changes in LTM1
            if LTM1_active == True:
                if high[i] > LTMHH1:
                    LTMHH1 = high[i]
                    if LTM1Cycle[int(prev_bar[i])] == 0:
                        if LTM1Cycle[i] == -1:
                            LTM1Cycle[i] = 0
                        else: 
                            LTM1Cycle[i] = 1
                    else:
                        if LTM1Cycle[i] == -1:
                            if low[i] < low[int(prev_bar[i])]:
                                LTM1Cycle[i] = -1
                            else:
                                LTM1Cycle[i] = 1
                        else: 
                            LTM1Cycle[i] = 1
                    LTM1Range[i] = LTMHH1 - LTMLL1
                    LTM2_active, STM1_active, STM2_active = False, False, False
                    LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    if LTM1Cycle[i-1] != LTM1Cycle[i]:
                        LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
                    LTM2Cycle[i], LTM2Range[i], STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                elif low[i] < LTMLL1:
                    LTMLL1 = low[i]
                    if LTM1Cycle[int(prev_bar[i])] == 0:
                        if LTM1Cycle[i] == 1:
                            LTM1Cycle[i] = 0
                        else: 
                            LTM1Cycle[i] = -1
                    else:
                        if LTM1Cycle[i] == 1:
                            if high[i] < high[int(prev_bar[i])]:
                                LTM1Cycle[i] = 1
                            else:
                                LTM1Cycle[i] = -1
                        else: 
                            LTM1Cycle[i] = -1
                    LTM1Range[i] = LTMHH1 - LTMLL1
                    LTM2_active, STM1_active, STM2_active = False, False, False
                    LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    if LTM1Cycle[i-1] != LTM1Cycle[i]:
                        LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
                    LTM2Cycle[i], LTM2Range[i], STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                else:
                    LTM1Cycle[i] = LTM1Cycle[i-1]
                    LTM1Range[i] = LTM1Range[i-1]

            # Changes in STM1Cycle
            if STM1_active == True:
                if high[i] > STMHH1:
                    STMHH1 = high[i]
                    if STM1Cycle[i] == -1:
                        STM1Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
                    else: 
                        STM1Cycle[i] = 1
                    STM1Range[i] = STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STMHH2, STMLL2 = np.nan, np.nan
                    STM2Cycle[i], STM2Range[i] = np.nan, np.nan
                    if STM1Cycle[i-1] != STM1Cycle[i]:
                        STM1STM2_switch = 0
                elif low[i] < STMLL1:
                    STMLL1 = low[i]
                    if STM1Cycle[i] == 1:
                        STM1Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
                    else: 
                        STM1Cycle[i] = -1
                    STM1Range[i] = STMHH1 - STMLL1
                    STM2_active, STM2_active = True, False
                    STMHH2, STMLL2 = np.nan, np.nan
                    STM2Cycle[i], STM2Range[i] = np.nan, np.nan
                    if STM1Cycle[i-1] != STM1Cycle[i]:
                        STM1STM2_switch = 0
                else:
                    STM1Cycle[i] = STM1Cycle[i-1]
                    STM1Range[i] = STM1Range[i-1]

            # Initiating STM1 when LTM2 does not exist
            if (LTM1Cycle[int(prev_bar[i])] == -1) and (LTM2_active == False) and (STM1_active == False):
                if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= LTMHH1):
                    STMHH1, STMLL1 = high[i], LTMLL1
                    STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle[i] = STM1Cycle[i-1]
                    STM1Range[i] = STM1Range[i-1]
            
            if (LTM1Cycle[int(prev_bar[i])] == 1) and (LTM2_active == False) and (STM1_active == False):
                if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= LTMLL1):
                    STMHH1, STMLL1 = LTMHH1, low[i]
                    STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle[i] = STM1Cycle[i-1]
                    STM1Range[i] = STM1Range[i-1]

            # Initiating STM1 when LTM2 does exist
            if (LTM2Cycle[int(prev_bar[i])] == -1) and (LTM2_active == True) and (STM2_active == False):
                if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= LTMHH2):
                    STMHH1, STMLL1 = high[i], LTMLL2
                    STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle[i] = STM1Cycle[i-1]
                    STM1Range[i] = STM1Range[i-1]

            if (LTM2Cycle[int(prev_bar[i])] == 1) and (LTM2_active == True) and (STM2_active == False):
                if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= LTMLL2):
                    STMHH1, STMLL1 = LTMHH2, low[i]
                    STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle[i] = STM1Cycle[i-1]
                    STM1Range[i] = STM1Range[i-1]

            #Changes in LTM2 
            if LTM2_active == True:
                if high[i] > LTMHH2:
                    LTMHH2 = high[i]
                    if LTM2Cycle[i] == -1:
                        LTM2Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
                    else: 
                        LTM2Cycle[i] = 1
                    LTM2Range[i] = LTMHH2 - LTMLL2
                    LTM2_active, STM1_active, STM2_active = True, False, False
                    STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                    STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
                    if LTM2Cycle[i-1] != LTM2Cycle[i]:
                        LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
                elif low[i] < LTMLL2:
                    LTMLL2 = low[i]
                    if LTM2Cycle[i] == 1:
                        LTM2Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
                    else: 
                        LTM2Cycle[i] = -1
                    LTM2Range[i] = LTMHH2 - LTMLL2
                    LTM2_active, STM1_active, STM2_active = True, False, False
                    STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                    STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
                    if LTM2Cycle[i-1] != LTM2Cycle[i]:
                        LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
                else:
                    LTM2Cycle[i] = LTM2Cycle[i-1]
                    LTM2Range[i] = LTM2Range[i-1]

            # Initializing LTM2
            # Converting STM1 to LTM1 when it crosses 50%
            if (STM1Range[i] >= 0.25*LTM1Range[i]):
                if STM1Cycle[i] == 1:
                    LTMHH2, LTMLL2 = STMHH1, min(LTMLL1, STMLL1)
                elif STM1Cycle[i] == -1:
                    LTMHH2, LTMLL2 = max(LTMHH1, STMHH1), STMLL1
                LTM2Cycle[i], LTM2Range[i] = STM1Cycle[i], LTMHH2 - LTMLL2
                STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
                LTM2_active, STM1_active, STM2_active = True, False, False
                if STM1STM2_switch == 1:
                    LTM2STM2_switch = 1
                    STM1STM2_switch = 0
                    LTM2STM1_switch = 0
                else:
                    if not np.isnan(STM1Cycle[i-1]):
                        LTM2STM1_switch = 1

            # Converting LTM2 to LTM1 when it exceeds range of LTM1
            if LTMHH1 and LTMLL1 and LTMHH2 and LTMLL2:
                if (LTM2Range[i] >= 0.5*LTM1Range[i]) | (((LTMHH2 == LTMHH1) and (LTMLL2 == LTMLL1)) | (LTMHH2 > LTMHH1) | (LTMLL2 < LTMLL1)):
                    if LTM2Cycle[i] == -1:
                        if max_LTMHH1_index > min_LTMLL1_index:
                            if LTM1Cycle[i] == 1:
                                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), LTMLL2
                            else:
                                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL1, LTMLL2)
                        else:
                            LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
                    else:
                        if max_LTMHH1_index > min_LTMLL1_index:
                            LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
                        else:
                            if LTM1Cycle[i] == -1:
                                LTMHH1, LTMLL1 = LTMHH2, min(LTMLL2, min_LTMLL1)
                            else:
                                LTMHH1, LTMLL1 = max(LTMHH1, LTMHH2), min(LTMLL2, min_LTMLL1)

                    LTM1Cycle[i], LTM1Range[i] = LTM2Cycle[i], LTMHH1 - LTMLL1
                    LTMHH2, LTMLL2, LTM2Cycle[i], LTM2Range[i] = np.nan, np.nan, np.nan, np.nan
                    LTM1_active, LTM2_active = True, False
                    if LTM2STM1_switch == 1:
                        LTM1STM1_switch = 1
                        LTM2STM1_switch = 0
                    elif LTM2STM2_switch == 1:
                        LTM1STM2_switch = 1
                        LTM2STM2_switch = 0
                    else:
                        LTM1LTM2_switch = 1
                else:
                    if not np.isnan(LTMHH2) and not np.isnan(LTMLL2) and np.isnan(LTM2Cycle[i]) and np.isnan(LTM2Range[i]):
                        LTM2Cycle[i] = LTM2Cycle[i-1]
                        LTM2Range[i] = LTM2Range[i-1]

            # Changes in STM2Cycle
            if STM2_active == True:
                if high[i] > STMHH2:
                    STMHH2 = high[i]
                    if STM2Cycle[i] == -1:
                        STM2Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
                    else: 
                        STM2Cycle[i] = 1
                    STM2Range[i] = STMHH1 - STMLL1
                    if STM1STM2_switch == 1:
                        STM1STM2_switch = 0
                    STM2_active = True
                elif low[i] < STMLL2:
                    STMLL2 = low[i]
                    if STM2Cycle[i] == 1:
                        STM2Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
                    else: 
                        STM2Cycle[i] = -1
                    STM2Range[i] = STMHH2 - STMLL2
                    if STM1STM2_switch == 1:
                        STM1STM2_switch = 0
                    STM2_active = True
                else:
                    STM2Cycle[i] = STM2Cycle[i-1]
                    STM2Range[i] = STM2Range[i-1]

            # Initializing STM2
            if LTM1_active and STM1_active:
                if STM1Cycle[int(prev_bar[i])] == -1:
                    if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= STMHH1):
                        STMHH2, STMLL2 = high[i], STMLL1
                        STM2Cycle[i], STM2Range[i] = 1, STMHH2 - STMLL2
                        STM2_active = True
                    else:
                        STM2Cycle[i] = STM2Cycle[i-1]
                        STM2Range[i] = STM2Range[i-1]
                if STM1Cycle[int(prev_bar[i])] == 1:
                    if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= STMLL1):
                        STMHH2, STMLL2 = STMHH1, low[i]
                        STM2Cycle[i], STM2Range[i] = -1, STMHH2 - STMLL2
                        STM2_active = True 
                    else:   
                        STM2Cycle[i] = STM2Cycle[i-1]
                        STM2Range[i] = STM2Range[i-1]

            if (STM2Range[i] >= 0.25*STM1Range[i]):
                STMHH1, STMLL1 = STMHH2, STMLL2
                STM1Cycle[i], STM1Range[i] = STM2Cycle[i], STMHH1 - STMLL1
                STMHH2, STMLL2, STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
                if not np.isnan(STM2Cycle[i-1]):
                    STM1STM2_switch = 1
                STM1_active, STM2_active = True, False

            #Shifting all cycles when STM3 comes into place back to LTM1, LTM2, STM1, STM2

            if LTM1_active and STM1_active and STM2_active:
                if STM2Cycle[int(prev_bar[i])] == -1:
                    if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= STMHH2):
                        STMHH1, STMLL1 = max(STMHH1, STMHH2, high[i]), min(STMLL1, STMLL2)
                        STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
                        STMHH2, STMLL2 = np.nan, np.nan
                        STM2Cycle[i], STM2Range[i] = np.nan, np.nan
                        STM1STM2_switch = 0
                        STM2_active = False
                if STM2Cycle[int(prev_bar[i])] == 1:
                    if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= STMLL1):
                        STMHH1, STMLL1 = max(STMHH1, STMHH2, high[i]), min(STMLL1, STMLL2)
                        STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
                        STMHH2, STMLL2 = np.nan, np.nan
                        STM2Cycle[i], STM2Range[i] = np.nan, np.nan
                        STM1STM2_switch = 0
                        STM2_active = False

            if np.isnan(LTM1Cycle[i-1]) and not np.isnan(LTM1Cycle[i]):
                LTM1Pos = close[i] if LTM1Cycle[i] == 1 else -1*close[i]
                LTM1Qty = 10
            if (LTM1Cycle[i-1] == 1 or LTM1Cycle[i-1] == 0) and LTM1Cycle[i] == -1:
                LTM1Pos = -1*close[i]
                LTM1PnL[i] = close[i] - LTM1Position[i-1]
                LTM1Qty = 10
            if (LTM1Cycle[i-1] == -1 or LTM1Cycle[i-1] == 0)  and LTM1Cycle[i] == 1:
                LTM1Pos = close[i]
                LTM1PnL[i] = -LTM1Position[i-1] - close[i]
                LTM1Qty = 10

            if np.isnan(STM1Cycle[i-1]) and not np.isnan(STM1Cycle[i]):
                STM1Pos = -close[i] if STM1Cycle[i] == 1 else close[i]
                STM1Qty = 1
            if STM1Cycle[i-1] == 1 and STM1Cycle[i] == -1:
                STM1Pos = close[i]
                STM1PnL[i] = -STM1Position[i-1] - close[i]
                STM1Qty = 1
            if STM1Cycle[i-1] == -1 and STM1Cycle[i] == 1:
                STM1Pos = -close[i]
                STM1PnL[i] = close[i] - STM1Position[i-1]
                STM1Qty = 1

            if np.isnan(LTM2Cycle[i-1]) and not np.isnan(LTM2Cycle[i]):
                LTM2Pos = -close[i] if LTM2Cycle[i] == 1 else close[i]
                LTM2Qty = 1
            if LTM2Cycle[i-1] == 1 and LTM2Cycle[i] == -1:
                LTM2Pos = close[i]
                LTM2PnL[i] = -LTM2Position[i-1] - close[i]
                LTM2Qty = 1
            if LTM2Cycle[i-1] == -1 and LTM2Cycle[i] == 1:
                LTM2Pos = -close[i]
                LTM2PnL[i] = close[i] - LTM2Position[i-1]
                LTM2Qty = 1

            if np.isnan(STM2Cycle[i-1]) and not np.isnan(STM2Cycle[i]):
                STM2Pos = -close[i] if STM2Cycle[i] == 1 else close[i]
                STM2Qty = 1
            if STM2Cycle[i-1] == 1 and STM2Cycle[i] == -1:
                STM2Pos = close[i]
                STM2PnL[i] = -STM2Position[i-1] - close[i]
                STM2Qty = 1
            if STM2Cycle[i-1] == -1 and STM2Cycle[i] == 1:
                STM2Pos = -close[i]
                STM2PnL[i] = close[i] - STM2Position[i-1]
                STM2Qty = 1
    
            if pd.isna(LTMHH2):
                LTM2Cycle[i], LTM2Range[i], LTM2STM1_switch, LTM2STM2_switch, LTM2QTY[i] = np.nan, np.nan, 0, 0, np.nan
            if pd.isna(STMHH1):
                STM1Cycle[i], STM1Range[i], STM1STM2_switch, STM1QTY[i] = np.nan, np.nan, 0, np.nan
            if pd.isna(STMHH2):
                STM2Cycle[i], STM2Range[i], STM2QTY[i] = np.nan, np.nan, np.nan

            if np.isnan(LTM1Cycle[i]) and not np.isnan(LTM1Cycle[i-1]):
                LTM1Pos = close[i]*-1*LTM1Cycle[i-1]
                LTM1PnL[i] = (close[i] - LTM1Position[i-1]) if LTM1Cycle[i-1] == 1 else (-LTM1Position[i-1] - close[i])
                LTM1Qty = 1
            if np.isnan(LTM2Cycle[i]) and not np.isnan(LTM2Cycle[i-1]):
                LTM2Pos = close[i]*LTM2Cycle[i-1]
                LTM2PnL[i] = (close[i] - LTM2Position[i-1]) if LTM2Cycle[i-1] == -1 else (-LTM2Position[i-1] - close[i])
                LTM2Qty = 1
            if np.isnan(STM1Cycle[i]) and not np.isnan(STM1Cycle[i-1]):
                STM1Pos = close[i]*STM1Cycle[i-1]
                STM1PnL[i] = (close[i] - STM1Position[i-1]) if STM1Cycle[i-1] == -1 else (-STM1Position[i-1] - close[i])
                STM1Qty = 1
            if np.isnan(STM2Cycle[i]) and not np.isnan(STM2Cycle[i-1]):
                STM2Pos = close[i]*STM2Cycle[i-1]
                STM2PnL[i] = (close[i] - STM2Position[i-1]) if STM2Cycle[i-1] == -1 else (-STM2Position[i-1] - close[i])
                STM2Qty = 1

            if np.isnan(LTM1Cycle[i]) and (LTM1Cycle[i-1] != LTM1Cycle[i-2]):
                LTM1Pos = None
                LTM1Qty = np.nan
            if np.isnan(LTM2Cycle[i]) and (LTM2Cycle[i-1] != LTM2Cycle[i-2]):
                LTM2Pos = None
                LTM2Qty = np.nan
            if np.isnan(STM1Cycle[i]) and (STM1Cycle[i-1] != STM1Cycle[i-2]):
                STM1Pos = None
                STM1Qty = np.nan
            if np.isnan(STM2Cycle[i]) and (STM2Cycle[i-1] != STM2Cycle[i-2]):
                STM2Pos = None
                STM2Qty = 1

            LTM1Position[i], LTM2Position[i], STM1Position[i], STM2Position[i] = LTM1Pos, LTM2Pos, STM1Pos, STM2Pos

            if ((LTM1Cycle[i] == 1 and LTM1Cycle[i-1] == -1) or (LTM1Cycle[i] == -1 and LTM1Cycle[i-1] == 1)) or (np.isnan(LTM1Cycle[i]) and not np.isnan(LTM1Cycle[i-1])) and not sessionBar[i]:
                LTM1Cycle_min, LTM1Cycle_max = min(LTM1Cycle_min, LTM1Range[i-1]), max(LTM1Cycle_max, LTM1Range[i-1])
            if ((LTM2Cycle[i] == 1 and LTM2Cycle[i-1] == -1) or (LTM2Cycle[i] == -1 and LTM2Cycle[i-1] == 1)) or (np.isnan(LTM2Cycle[i]) and not np.isnan(LTM2Cycle[i-1])) and not sessionBar[i]:
                LTM2Cycle_min, LTM2Cycle_max = min(LTM2Cycle_min, LTM2Range[i-1]), max(LTM2Cycle_max, LTM2Range[i-1])
            if ((STM1Cycle[i] == 1 and STM1Cycle[i-1] == -1) or (STM1Cycle[i] == -1 and STM1Cycle[i-1] == 1)) or (np.isnan(STM1Cycle[i]) and not np.isnan(STM1Cycle[i-1])) and not sessionBar[i]:
                STM1Cycle_min, STM1Cycle_max = min(STM1Cycle_min, STM1Range[i-1]), max(STM1Cycle_max, STM1Range[i-1])
            if ((STM2Cycle[i] == 1 and STM2Cycle[i-1] == -1) or (STM2Cycle[i] == -1 and STM2Cycle[i-1] == 1)) or (np.isnan(STM2Cycle[i]) and not np.isnan(STM2Cycle[i-1])) and not sessionBar[i]:
                STM2Cycle_min, STM2Cycle_max = min(STM2Cycle_min, STM2Range[i-1]), max(STM2Cycle_max, STM2Range[i-1])

            if i < len(df1)-1:
                if date[i] != date[i+1]:
                    LTM1Pos, LTM2Pos, STM1Pos, STM2Pos = None, None, None, None
                    if LTM1Cycle[i] == -1:
                        LTM1PnL[i] = -LTM1Position[i] - close[i]
                        LTM1Position[i] = close[i]
                        LTM1Qty = 10
                    elif LTM1Cycle[i] == 1:
                        LTM1PnL[i] = close[i] - LTM1Position[i]
                        LTM1Position[i] = -1*close[i]
                        LTM1Qty = 10
                    if LTM2Cycle[i] == 1:
                        LTM2PnL[i] = -LTM2Position[i] - close[i]
                        LTM2Position[i] = close[i]
                        LTM2Qty = 1
                    elif LTM2Cycle[i] == -1:
                        LTM2PnL[i] = close[i] - LTM2Position[i]
                        LTM2Position[i] = -1*close[i]
                        LTM2Qty = 1
                    if STM1Cycle[i] == 1:
                        STM1PnL[i] = -STM1Position[i] - close[i]
                        STM1Position[i] = close[i]
                        STM1Qty = 1
                    elif STM1Cycle[i] == -1:
                        STM1PnL[i] = close[i] - STM1Position[i]
                        STM1Position[i] = -1*close[i]
                        STM1Qty = 1
                    if STM2Cycle[i] == 1:
                        STM2PnL[i] = -STM2Position[i] - close[i]
                        STM2Position[i] = close[i]
                        STM2Qty = 1
                    elif STM2Cycle[i] == -1:
                        STM2PnL[i] = close[i] - STM2Position[i]
                        STM2Position[i] = -1*close[i]
                        STM2Qty = 1

        if LTMLL1 < min_LTMLL1:
            min_LTMLL1, min_LTMLL1_index = LTMLL1, i
        if LTMHH1 > max_LTMHH1:
            max_LTMHH1, max_LTMHH1_index = LTMHH1, i

        LTM1QTY[i], LTM2QTY[i], STM1QTY[i], STM2QTY[i] = LTM1Qty, LTM2Qty, STM1Qty, STM2Qty
        LTM1CycleMin_array[i], LTM1CycleMax_array[i], LTM2CycleMin_array[i], LTM2CycleMax_array[i] = LTM1Cycle_min, LTM1Cycle_max, LTM2Cycle_min, LTM2Cycle_max
        STM1CycleMin_array[i], STM1CycleMax_array[i], STM2CycleMin_array[i], STM2CycleMax_array[i] = STM1Cycle_min, STM1Cycle_max, STM2Cycle_min, STM2Cycle_max
        
        if np.isfinite(LTM1CycleMin_array[i]) and (LTM1CycleMax_array[i] != 0) and ((LTM1CycleMax_array[i] - LTM1CycleMin_array[i]) != 0):
            LTM1Norm_array[i] = ((LTM1Range[i] - LTM1CycleMin_array[i])/(LTM1CycleMax_array[i] - LTM1CycleMin_array[i])).round(2)
            LTM1Norm_array[i] = min(LTM1Norm_array[i], 1)
            LTM1Norm_array[i] = max(LTM1Norm_array[i], -1)
        if np.isfinite(LTM2CycleMin_array[i]) and (LTM2CycleMax_array[i] != 0) and ((LTM2CycleMax_array[i] - LTM2CycleMin_array[i]) != 0):
            LTM2Norm_array[i] =  ((LTM2Range[i] - LTM2CycleMin_array[i])/(LTM2CycleMax_array[i] - LTM2CycleMin_array[i])).round(2)
            LTM2Norm_array[i] = min(LTM2Norm_array[i], 1)
            LTM2Norm_array[i] = max(LTM2Norm_array[i], -1)
        if np.isfinite(STM1CycleMin_array[i]) and (STM1CycleMax_array[i] != 0) and ((STM1CycleMax_array[i] - STM1CycleMin_array[i]) != 0):
            STM1Norm_array[i] = ((STM1Range[i] - STM1CycleMin_array[i])/(STM1CycleMax_array[i] - STM1CycleMin_array[i])).round(2)
            STM1Norm_array[i] = min(STM1Norm_array[i], 1)
            STM1Norm_array[i] = max(STM1Norm_array[i], -1)
        if np.isfinite(STM2CycleMin_array[i]) and (STM2CycleMax_array[i] != 0) and ((STM2CycleMax_array[i] - STM2CycleMin_array[i]) != 0):
            STM2Norm_array[i] = ((STM2Range[i] - STM2CycleMin_array[i])/(STM2CycleMax_array[i] - STM2CycleMin_array[i])).round(2)
            STM2Norm_array[i] = min(STM2Norm_array[i], 1)
            STM2Norm_array[i] = max(STM2Norm_array[i], -1)

        LTMHH1_array[i], LTMLL1_array[i], LTMHH2_array[i], LTMLL2_array[i] = LTMHH1, LTMLL1, LTMHH2, LTMLL2
        STMHH1_array[i], STMLL1_array[i], STMHH2_array[i], STMLL2_array[i] = STMHH1, STMLL1, STMHH2, STMLL2
    
        LTM1_active_array[i], LTM2_active_array[i], STM1_active_array[i], STM2_active_array[i] = LTM1_active, LTM2_active, STM1_active, STM2_active
        LTM1LTM2_switch_array[i], LTM1STM1_switch_array[i], LTM1STM2_switch_array[i], LTM2STM1_switch_array[i], LTM2STM2_switch_array[i], STM1STM2_switch_array[i] = LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch

        double_last_LTM1Cycle[i], double_last_LTM2Cycle[i], double_last_STM1Cycle[i], double_last_STM2Cycle[i] = LTM1Cycle[i-1], LTM2Cycle[i-1], STM1Cycle[i-1], STM2Cycle[i-1]
        min_LTMLL1_array[i], max_LTMHH1_array[i], min_LTMLL1_index_array[i], max_LTMHH1_index_array[i] = min_LTMLL1, max_LTMHH1, min_LTMLL1_index, max_LTMHH1_index

        if not np.isnan(prev_bar[i]):
            prev_high[i], prev_low[i], prev_LTM1Cycle[i], prev_LTM1Range[i] = high[int(prev_bar[i])], low[int(prev_bar[i])], LTM1Cycle[int(prev_bar[i])], LTM1Range[int(prev_bar[i])]
            prev_LTM2Cycle[i], prev_LTM2Range[i], prev_STM1Cycle[i], prev_STM1Range[i] = LTM2Cycle[int(prev_bar[i])], LTM2Range[int(prev_bar[i])], STM1Cycle[int(prev_bar[i])], STM1Range[int(prev_bar[i])]
            prev_STM2Cycle[i], prev_STM2Range[i] = STM2Cycle[int(prev_bar[i])], STM2Range[int(prev_bar[i])]

    df1['LTMHH1'], df1['LTMLL1'], df1['LTM1Cycle'], df1['LTM1Range'], df1['LTM1Position'], df1['LTM1PnL'], df1['LTMHH2'], df1['LTMLL2'], df1['LTM2Cycle'], df1['LTM2Range'], df1['LTM2Position'] = LTMHH1_array, LTMLL1_array, LTM1Cycle, LTM1Range, LTM1Position, LTM1PnL, LTMHH2_array, LTMLL2_array, LTM2Cycle, LTM2Range, LTM2Position
    df1['STMHH1'], df1['STMLL1'], df1['STM1Cycle'], df1['STM1Range'], df1['STM1Position'], df1['STMHH2'], df1['STMLL2'], df1['STM2Cycle'], df1['STM2Range'], df1['STM2Position'] = STMHH1_array, STMLL1_array, STM1Cycle, STM1Range, STM1Position, STMHH2_array, STMLL2_array, STM2Cycle, STM2Range, STM2Position
    df1['LTM1_active'], df1['LTM2_active'], df1['STM1_active'], df1['STM2_active'] = LTM1_active_array, LTM2_active_array, STM1_active_array, STM2_active_array
    df1['LTM1LTM2_switch'], df1['LTM1STM1_switch'], df1['LTM1STM2_switch'], df1['LTM2STM1_switch'], df1['LTM2STM2_switch'], df1['STM1STM2_switch'] = LTM1LTM2_switch_array, LTM1STM1_switch_array, LTM1STM2_switch_array, LTM2STM1_switch_array, LTM2STM2_switch_array, STM1STM2_switch_array
    df1['PrevHigh'], df1['PrevLow'], df1['PrevLTM1Cycle'], df1['PrevLTM1Range'] = prev_high, prev_low, prev_LTM1Cycle, prev_LTM1Range
    df1['PrevLTM2Cycle'], df1['PrevLTM2Range'], df1['PrevSTM1Cycle'], df1['PrevSTM1Range'] = prev_LTM2Cycle, prev_LTM2Range, prev_STM1Cycle, prev_STM1Range
    df1['PrevSTM2Cycle'], df1['PrevSTM2Range'] = prev_STM2Cycle, prev_STM2Range
    df1['double_last_LTM1Cycle'], df1['double_last_LTM2Cycle'], df1['double_last_STM1Cycle'], df1['double_last_STM2Cycle'] = double_last_LTM1Cycle, double_last_LTM2Cycle, double_last_STM1Cycle, double_last_STM2Cycle
    df1['min_LTMLL1'], df1['max_LTMHH1'], df1['min_LTMLL1_index'], df1['max_LTMHH1_index'] = min_LTMLL1_array, max_LTMHH1_array, min_LTMLL1_index_array, max_LTMHH1_index_array
    df1['LTM2PnL'], df1['STM1PnL'], df1['STM2PnL'] = LTM2PnL, STM1PnL, STM2PnL
 #   df1['LTM1Norm'], df1['LTM1Qty'], df1['LTM2Norm'], df1['LTM2Qty'], df1['LTM2PnL'] = LTM1Norm_array, LTM1QTY, LTM2Norm_array, LTM2QTY, LTM2PnL
 #   df1['STM1Norm'], df1['STM1Qty'], df1['STM1PnL'], df1['STM2Norm'], df1['STM2Qty'], df1['STM2PnL'] = STM1Norm_array, STM1QTY, STM1PnL, STM2Norm_array, STM2QTY, STM2PnL

    return df1

def calculate_LSTM_2(df):
    df1 = df.copy()

    df1['CloseOpen'] = df1['Close'] - df1['Open']
    df1['CloseOpen'] = np.where(df1['CloseOpen'] > 0, 1, df1['CloseOpen'])
    df1['CloseOpen'] = np.where(df1['CloseOpen'] < 0, -1, df1['CloseOpen'])
    df1['CloseOpen'] = np.where(df1['CloseOpen'] == 0, 0, df1['CloseOpen'])

    df1['Range'] = (df1['High'] - df1['Low']).round(2)
    df1['MeanRange'] = df1['Range'].expanding().mean().reset_index(level=0, drop=True).round(2)
    df1['SumOfSquaresRange'] = np.square(df1['Range'] - df1['MeanRange']).cumsum()
    df1['StdRange'] = df1['Range'].expanding().std().reset_index(level=0, drop=True).round(2)
    df1['ZScoreRange'] = ((df1['Range'] - df1['MeanRange'])/df1['StdRange']).round(2)

    df1['VolRange'] = (df1.groupby('Date')['Close'].expanding().apply(lambda x: x.max() - x.min()).reset_index(level=0, drop=True))

    df1['LTM1CPnL'] = np.where((df1['LTM1Position'] > 0) & (df1['Close'] > df1['LTM1Position']), df1['Close'] - df1['LTM1Position'], np.nan)
    df1['LTM1CPnL'] = np.where((df1['LTM1Position'] < 0) & (df1['Close'] < -1*df1['LTM1Position']), -1*df1['LTM1Position']-df1['Close'], df1['LTM1CPnL'])
    df1['MeanLTM1CPnL'] = df1['LTM1CPnL'].expanding().mean().round(2)
    diff = df1['LTM1CPnL'] - df1['MeanLTM1CPnL']
    squared = np.square(diff.fillna(0))
    df1['SumOfSquaresLTM1CPnL'] = squared.cumsum()
    df1['StdLTM1CPnL'] = df1['LTM1CPnL'].expanding().std().round(2)
    df1['ZScoreLTM1CPnL'] = ((df1['LTM1CPnL'] - df1['MeanLTM1CPnL'])/df1['StdLTM1CPnL']).round(2)

    df1['ZScoreChange'] = np.floor(df1['ZScoreRange'])
    df1['ZScoreChange'] = np.where(df1['ZScoreChange'] < 2, np.nan, df1['ZScoreChange'])
    df1['PartialQuantity'] = np.where(~np.isnan(df1['ZScoreChange']) & np.isnan(df1['ZScoreChange'].shift(1)), df1['ZScoreChange']/2, np.nan)
    df1['PartialQuantity'] = np.where(~np.isnan(df1['ZScoreChange']) & ~np.isnan(df1['ZScoreChange'].shift(1)), (df1['ZScoreChange']-df1['ZScoreChange'].shift(1))/2, df1['PartialQuantity'])

    df1['LTM2CPnL'] = np.where((df1['LTM2Position'] > 0) & (df1['Close'] > df1['LTM2Position']), df1['Close'] - df1['LTM2Position'], np.nan)
    df1['LTM2CPnL'] = np.where((df1['LTM2Position'] < 0) & (df1['Close'] < -1*df1['LTM2Position']), -1*df1['LTM2Position']-df1['Close'], df1['LTM2CPnL'])
    df1['MeanLTM2CPnL'] = df1['LTM2CPnL'].expanding().mean().round(2)
    df1['StdLTM2CPnL'] = df1['LTM2CPnL'].expanding().std().round(2)
    df1['ZScoreLTM2CPnL'] = ((df1['LTM2CPnL'] - df1['MeanLTM2CPnL'])/df1['StdLTM2CPnL']).round(2)

    df1['STM1CPnL'] = np.where((df1['STM1Position'] > 0) & (df1['Close'] > df1['STM1Position']), df1['Close'] - df1['STM1Position'], np.nan)
    df1['STM1CPnL'] = np.where((df1['STM1Position'] < 0) & (df1['Close'] < -1*df1['STM1Position']), -1*df1['STM1Position']-df1['Close'], df1['STM1CPnL'])
    df1['MeanSTM1CPnL'] = df1['STM1CPnL'].expanding().mean().round(2)
    df1['StdSTM1CPnL'] = df1['STM1CPnL'].expanding().std().round(2)
    df1['ZScoreSTM1CPnL'] = ((df1['STM1CPnL'] - df1['MeanSTM1CPnL'])/df1['StdSTM1CPnL']).round(2)

    df1['STM2CPnL'] = np.where((df1['STM2Position'] > 0) & (df1['Close'] > df1['STM2Position']), df1['Close'] - df1['STM2Position'], np.nan)
    df1['STM2CPnL'] = np.where((df1['STM2Position'] < 0) & (df1['Close'] < -1*df1['STM2Position']), -1*df1['STM2Position']-df1['Close'], df1['STM2CPnL'])
    df1['MeanSTM2CPnL'] = df1['STM2CPnL'].expanding().mean().round(2)
    df1['StdSTM2CPnL'] = df1['STM2CPnL'].expanding().std().round(2)
    df1['ZScoreSTM2CPnL'] = ((df1['STM2CPnL'] - df1['MeanSTM2CPnL'])/df1['StdSTM2CPnL']).round(2)

    df1 = df1.drop(columns = ['VolRange', 'ZScoreLTM2CPnL', 'ZScoreSTM1CPnL', 'ZScoreSTM2CPnL',
                              'MeanLTM2CPnL', 'StdLTM2CPnL', 'MeanSTM1CPnL', 'StdSTM1CPnL', 'MeanSTM2CPnL', 'StdSTM2CPnL', 'LTM2CPnL', 'STM1CPnL', 'STM2CPnL'])

    return df1

def calculate_LSTM_3(df):
    df = df.copy()
    
    ZScoreChange, PartialQuantity, CloseOpen = df['ZScoreChange'].values, df['PartialQuantity'].values, df['CloseOpen'].values
    LTM1Position, LTM1Cycle = df['LTM1Position'].values, df['LTM1Cycle'].values
    close, ZScoreLTM1CPnL, date = df['Close'].values, df['ZScoreLTM1CPnL'].values, df['Date'].values
    min_point, max_point = np.inf, 0
    max_point_array, min_point_array = np.full(len(df), np.nan), np.full(len(df), np.nan)
    LTM1Quantity, MaxProfit, LTM1PNL, LTM1CumPNL = np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan)
    for i in range(len(df)):
        if (LTM1Position[i] != LTM1Position[i-1]) and (date[i] == date[i-1]):
            if LTM1Position[i] > 0:
                LTM1PNL[i] = (-LTM1Position[i-1] - close[i])*LTM1Quantity[i-1] 
            else:
                LTM1PNL[i] = (close[i] - LTM1Position[i-1])*LTM1Quantity[i-1]
            LTM1Quantity[i] = 10
            min_point, max_point = np.inf, 0
        else:
            if np.isnan(PartialQuantity[i]) or (PartialQuantity[i] == 0):
                LTM1Quantity[i] = LTM1Quantity[i-1]
                MaxProfit[i] = MaxProfit[i-1]
            else:
                if LTM1Cycle[i] == CloseOpen[i]:
                    if LTM1Cycle[i] == -1:
                        if close[i] <= min_point and (ZScoreLTM1CPnL[i] > -0.9 or (LTM1CumPNL[i-1] < 0 and ~np.isnan(ZScoreLTM1CPnL[i]))):
                            min_point = close[i]
                            MaxProfit[i] = min_point
                            if LTM1Quantity[i-1] != 0:
                                LTM1PNL[i] = (-LTM1Position[i] - close[i])*PartialQuantity[i] 
                            LTM1Quantity[i] = LTM1Quantity[i-1] - PartialQuantity[i] 
                        else:
                            LTM1Quantity[i] = LTM1Quantity[i-1]
                            MaxProfit[i] = MaxProfit[i-1]
                    elif LTM1Cycle[i] == 1:
                        if close[i] >= max_point and (ZScoreLTM1CPnL[i] > -0.9 or (LTM1CumPNL[i-1] < 0 and ~np.isnan(ZScoreLTM1CPnL[i]))):
                            max_point = close[i]
                            MaxProfit[i] = max_point
                            if LTM1Quantity[i-1] != 0:
                                LTM1PNL[i] = (close[i] - LTM1Position[i])*PartialQuantity[i] 
                            LTM1Quantity[i] = LTM1Quantity[i-1] - PartialQuantity[i] 
                        else:
                            LTM1Quantity[i] = LTM1Quantity[i-1]
                            MaxProfit[i] = MaxProfit[i-1]
                else:
                    LTM1Quantity[i] = LTM1Quantity[i-1]
                    MaxProfit[i] = MaxProfit[i-1]
            LTM1Quantity[i] = np.maximum(0, LTM1Quantity[i])
        
        if np.isnan(LTM1PNL[i]):
            LTM1CumPNL[i] = LTM1CumPNL[i-1]
        else:
            if np.isnan(LTM1CumPNL[i-1]):
                LTM1CumPNL[i] = LTM1PNL[i]
            else:
                LTM1CumPNL[i] = LTM1PNL[i] + LTM1CumPNL[i-1]

        if (date[i] != date[i-1]):
            LTM1CumPNL[i] = 0

        max_point_array[i], min_point_array[i] = max_point, min_point

    df['LTM1Quantity'] = LTM1Quantity
    df['max_point'], df['min_point'] = max_point_array, min_point_array
    df['MaxProfit'], df['LTM1PNL'], df['LTM1CumPNL'] = MaxProfit, LTM1PNL, LTM1CumPNL

    return df

def calculate_live_indicators(new_row, prev_row, intervals, element):
    for i, interval in enumerate(intervals):
        offset = i * element
        index = prev_row[0]
        new_group, prev_group, sessionBar = new_row[offset + 8], prev_row[offset + 8], prev_row[offset + 13]
        open_price, high, low, close = new_row[offset + 3], new_row[offset + 4], new_row[offset + 5], new_row[offset + 6]
        LTM1_active, LTM2_active, STM1_active, STM2_active = prev_row[offset + 35], prev_row[offset + 36], prev_row[offset + 37], prev_row[offset + 38]
        LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = prev_row[offset + 39], prev_row[offset + 40], prev_row[offset + 41], prev_row[offset + 42], prev_row[offset + 43], prev_row[offset + 44]
        
        prev_high = prev_row[offset+45] if new_group == prev_group else prev_row[offset+4]
        prev_low = prev_row[offset+46] if new_group == prev_group else prev_row[offset+5]
        prev_LTM1Cycle = prev_row[offset+47] if new_group == prev_group else prev_row[offset+16]
        prev_LTM2Cycle = prev_row[offset+49] if new_group == prev_group else prev_row[offset+22]
        prev_STM1Cycle = prev_row[offset+51] if new_group == prev_group else prev_row[offset+27]
        prev_STM2Cycle = prev_row[offset+53] if new_group == prev_group else prev_row[offset+32]
        prev_LTM1Range = prev_row[offset+48] if new_group == prev_group else prev_row[offset+17]
        prev_LTM2Range = prev_row[offset+50] if new_group == prev_group else prev_row[offset+23]
        prev_STM1Range = prev_row[offset+52] if new_group == prev_group else prev_row[offset+28]
        prev_STM2Range = prev_row[offset+54] if new_group == prev_group else prev_row[offset+33]
        double_last_LTM1Cycle = prev_row[offset+55]
        double_last_LTM2Cycle = prev_row[offset+56]
        double_last_STM1Cycle = prev_row[offset+57]
        double_last_STM2Cycle = prev_row[offset+58]
        min_LTMLL1 = prev_row[offset+59]
        max_LTMHH1 = prev_row[offset+60]
        min_LTMLL1_index = prev_row[offset+61]
        max_LTMHH1_index = prev_row[offset+62]
        last_LTM1Quantity = prev_row[offset+79]
        LTM1Quantity = last_LTM1Quantity
        max_point = prev_row[offset+80]
        min_point = prev_row[offset+81]
        last_MaxProfit = prev_row[offset+82]	
        MaxProfit = np.nan
        LTM1PNL, LTM2PnL, STM1PnL, STM2PnL = np.nan, np.nan, np.nan, np.nan	
        last_LTM1CumPNL = prev_row[offset+84]
        LTM1CumPNL = last_LTM1CumPNL

        close_open, range_price = (close - open_price), (high - low)
        if close_open > 0:
            close_open = 1
        elif close_open < 0:
            close_open = -1
        else:
            close_open = 0
        current_date, prev_date = new_row[1], prev_row[1]
        session = 0 if current_date != prev_date else np.nan
        if session == 0 and new_group != prev_group:
            sessionBar = True
        if sessionBar == 1:
            if session == 0:
                sessionBar = True
            else:
                if new_group == prev_group:
                    sessionBar = True
                else:
                    sessionBar = False

        LTMHH1, LTMLL1, LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = prev_row[offset + 14], prev_row[offset + 15], prev_row[offset + 20], prev_row[offset + 21], prev_row[offset + 25], prev_row[offset + 26], prev_row[offset + 30], prev_row[offset + 31] 
        last_LTM1Cycle, last_LTM1Range, last_LTM2Cycle, last_LTM2Range, last_STM1Cycle, last_STM1Range, last_STM2Cycle, last_STM2Range = prev_row[offset + 16], prev_row[offset + 17], prev_row[offset + 22], prev_row[offset + 23], prev_row[offset + 27], prev_row[offset + 28], prev_row[offset + 32], prev_row[offset + 33] 
        LTM1Cycle, LTM1Range, LTM2Cycle, LTM2Range, STM1Cycle, STM1Range, STM2Cycle, STM2Range = last_LTM1Cycle, last_LTM1Range, last_LTM2Cycle, last_LTM2Range, last_STM1Cycle, last_STM1Range, last_STM2Cycle, last_STM2Range
        last_LTM1Position, LTM1PnL, last_LTM2Position, last_STM1Position, last_STM2Position = prev_row[offset + 18], prev_row[offset + 19], prev_row[offset + 24], prev_row[offset + 29], prev_row[offset + 34]
        LTM1Position, LTM2Position, STM1Position, STM2Position = last_LTM1Position, last_LTM2Position, last_STM1Position, last_STM2Position
        meanRange, sumofsquaresRange = prev_row[offset + 68], prev_row[offset + 69]
        meanRange = (meanRange*index + range_price)/(index+1)
        sumofsquaresRange += np.square(range_price - meanRange)
        stdRange = np.sqrt(sumofsquaresRange/(index))
        ZScoreRange = (range_price - meanRange)/(stdRange)
        if LTM1Position > 0 and close > LTM1Position:
            LTM1CPnL = close - LTM1Position
        elif LTM1Position < 0 and close < abs(LTM1Position):
            LTM1CPnL = abs(LTM1Position) - close
        else:
            LTM1CPnL = np.nan

        meanLTM1CPnL, sumofsquaresLTM1CPnL = prev_row[offset + 73], prev_row[offset + 74]
        if np.isnan(LTM1CPnL):
            stdLTM1CPnL = prev_row[offset + 75]
        else:
            meanLTM1CPnL = (meanLTM1CPnL*index + LTM1CPnL)/(index+1)
            sumofsquaresLTM1CPnL += np.square(LTM1CPnL - meanLTM1CPnL)
            stdLTM1CPnL = np.sqrt(sumofsquaresLTM1CPnL/(index))
        ZScoreLTM1CPnL = (LTM1CPnL - meanLTM1CPnL)/(stdLTM1CPnL)

        prev_ZscoreChange = prev_row[offset + 77]
        ZscoreChange = np.floor(ZScoreRange)
        ZscoreChange = np.nan if ZscoreChange < 2 else ZscoreChange
        if not np.isnan(ZscoreChange) and np.isnan(prev_ZscoreChange): 
            partialQuantity = ZscoreChange/2
        elif not np.isnan(ZscoreChange) and not np.isnan(prev_ZscoreChange):
            partialQuantity = (ZscoreChange - prev_ZscoreChange)/2
        else:
            partialQuantity = np.nan

        if sessionBar:
            LTMHH1, LTMLL1 = high, low
            LTM1Cycle = 0
            LTM1Range = LTMHH1 - LTMLL1
            LTM1_active, LTM2_active, STM1_active, STM2_active = True, False, False, False
            LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
            min_LTMLL1, max_LTMHH1 = np.inf, 0    
            LTM1Position, LTM2Position, STM1Position, STM2Position = np.nan, np.nan, np.nan, np.nan
            LTM1Qty, LTM2Qty, STM1Qty, STM2Qty = np.nan, np.nan, np.nan, np.nan
            LTM1PnL, LTM2PnL, STM1PnL, STM2PnL = np.nan, np.nan, np.nan, np.nan
            LTMHH2, LTMLL2, LTM2Cycle, LTM2Range = np.nan, np.nan, np.nan, np.nan
            STMHH1, STMLL1, STM1Cycle, STM1Range = np.nan, np.nan, np.nan, np.nan
            STMHH2, STMLL2, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan
        else:
#            if j == 20169:
#                print("1 | STM1Cycle: ", STM1Cycle)
            if LTM1_active == 1:
                if high > LTMHH1:
                    LTMHH1 = high
                    if prev_LTM1Cycle == 0:
                        LTM1Cycle = 1
                    else:
                        if LTM1Cycle == -1:
                            if low < prev_low:
                                LTM1Cycle = -1
                            else:
                                LTM1Cycle = 1
                        else: 
                            LTM1Cycle = 1
                    LTM1Range = LTMHH1 - LTMLL1
                    LTM2_active, STM1_active, STM2_active = False, False, False
                    LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    if last_LTM1Cycle != LTM1Cycle:
                        LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
                    LTM2Cycle, LTM2Range, STM1Cycle, STM1Range, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                elif low < LTMLL1:
                    LTMLL1 = low
                    if prev_LTM1Cycle == 0:
                        LTM1Cycle = -1
                    else:
                        if LTM1Cycle == 1:
                            if high < prev_high:
                                LTM1Cycle = 1
                            else:
                                LTM1Cycle = -1
                        else: 
                            LTM1Cycle = -1
                    LTM1Range = LTMHH1 - LTMLL1
                    LTM2_active, STM1_active, STM2_active = False, False, False
                    LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                    if last_LTM1Cycle != LTM1Cycle:
                        LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
                    LTM2Cycle, LTM2Range, STM1Cycle, STM1Range, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
                else:
                    LTM1Cycle = last_LTM1Cycle
                    LTM1Range = last_LTM1Range

 #           if j == 20169:
 #               print("2 | STM1Cycle: ", STM1Cycle)
            if STM1_active == 1:
                if high >= STMHH1:
                    STMHH1 = high
                    if STM1Cycle == -1:
                        STM1Cycle = -1 if low < prev_low else 1
                    else: 
                        STM1Cycle = 1
                    STM1Range = STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STMHH2, STMLL2 = np.nan, np.nan
                    STM2Cycle, STM2Range = np.nan, np.nan
                    if last_STM1Cycle != STM1Cycle:
                        STM1STM2_switch = 0
                elif low <= STMLL1:
                    STMLL1 = low
                    if STM1Cycle == 1:
                        STM1Cycle = 1 if high < prev_high else -1
                    else: 
                        STM1Cycle = -1
                    STM1Range = STMHH1 - STMLL1
                    STM2_active, STM2_active = True, False
                    STMHH2, STMLL2 = np.nan, np.nan
                    STM2Cycle, STM2Range = np.nan, np.nan
                    if last_STM1Cycle != STM1Cycle:
                        STM1STM2_switch = 0
                else:
                    STM1Cycle = last_STM1Cycle
                    STM1Range = last_STM1Range

 #           if j == 20169:
 #               print("3 | STM1Cycle: ", STM1Cycle)

            # Initiating STM1 when LTM2 does not exist
            if (prev_LTM1Cycle == -1) and (LTM2_active == 0) and (STM1_active == 0):
                if (high > prev_high) & (low >= prev_low) & (high <= LTMHH1):
                    STMHH1, STMLL1 = high, LTMLL1
                    STM1Cycle, STM1Range = 1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle = last_STM1Cycle
                    STM1Range = last_STM1Range

#            if j == 20169:
#                print("4 | STM1Cycle: ", STM1Cycle)
            
            if (prev_LTM1Cycle == 1) and (LTM2_active == 0) and (STM1_active == 0):
                if (low < prev_low) & (high <= prev_high) & (low >= LTMLL1):
                    STMHH1, STMLL1 = LTMHH1, low
                    STM1Cycle, STM1Range = -1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle = last_STM1Cycle
                    STM1Range = last_STM1Range

#            if j == 20169:
#                print("5 | STM1Cycle: ", STM1Cycle)

            # Initiating STM1 when LTM2 does exist
            if (prev_LTM2Cycle == -1) and (LTM2_active == 1) and (STM2_active == 0):
                if (high > prev_high) & (low >= prev_low) & (high <= LTMHH2):
                    STMHH1, STMLL1 = high, LTMLL2
                    STM1Cycle, STM1Range = 1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle = last_STM1Cycle
                    STM1Range = last_STM1Range

#            if j == 20169:
#                print("6 | STM1Cycle: ", STM1Cycle)

            if (prev_LTM2Cycle == 1) and (LTM2_active == 1) and (STM2_active == 0):
                if (low < prev_low) & (high <= prev_high) & (low >= LTMLL2):
                    STMHH1, STMLL1 = LTMHH2, low
                    STM1Cycle, STM1Range = -1, STMHH1 - STMLL1
                    STM1_active, STM2_active = True, False
                    STM1STM2_switch = 0
                else:
                    STM1Cycle = last_STM1Cycle
                    STM1Range = last_STM1Range

 #           if j == 20169:
 #               print("7 | STM1Cycle: ", STM1Cycle)

             #Changes in LTM2 
            if LTM2_active == 1:
                if high > LTMHH2:
                    LTMHH2 = high
                    if LTM2Cycle == -1:
                        LTM2Cycle = -1 if low < prev_low else 1
                    else: 
                        LTM2Cycle = 1
                    LTM2Range = LTMHH2 - LTMLL2
                    LTM2_active, STM1_active, STM2_active = True, False, False
                    STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                    STM1Cycle, STM1Range, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan
                    if last_LTM2Cycle != LTM2Cycle:
                        LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
                elif low < LTMLL2:
                    LTMLL2 = low
                    if LTM2Cycle == 1:
                        LTM2Cycle = 1 if high < prev_high else -1
                    else: 
                        LTM2Cycle = -1
                    LTM2Range = LTMHH2 - LTMLL2
                    LTM2_active, STM1_active, STM2_active = True, False, False
                    STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                    STM1Cycle, STM1Range, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan
                    if last_LTM2Cycle != LTM2Cycle:
                        LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
                else:
                    LTM2Cycle = last_LTM2Cycle
                    LTM2Range = last_LTM2Range

 #           if j == 20169:
 #               print("8 | STM1Cycle: ", STM1Cycle)

            # Initializing LTM2
            # Converting STM1 to LTM1 when it crosses 50%

            if (STM1Range >= 0.25*LTM1Range):
                if STM1Cycle == 1:
                    LTMHH2, LTMLL2 = STMHH1, min(LTMLL1, STMLL1)
                elif STM1Cycle == -1:
                    LTMHH2, LTMLL2 = max(LTMHH1, STMHH1), STMLL1
                LTM2Cycle, LTM2Range = STM1Cycle, LTMHH2 - LTMLL2
                STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
                STM1Cycle, STM1Range, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan
                LTM2_active, STM1_active, STM2_active = True, False, False
                if STM1STM2_switch == 1:
                    LTM2STM2_switch = 1
                    STM1STM2_switch = 0
                    LTM2STM1_switch = 0
                else:
                    if not np.isnan(last_STM1Cycle):
                        LTM2STM1_switch = 1

 #           if j == 20169:
 #               print("9 | STM1Cycle: ", STM1Cycle)

            # Converting LTM2 to LTM1 when it exceeds range of LTM1
            if LTMHH1 and LTMLL1 and LTMHH2 and LTMLL2:
                if (LTM2Range >= 0.5*LTM1Range) | (((LTMHH2 == LTMHH1) and (LTMLL2 == LTMLL1)) | (LTMHH2 > LTMHH1) | (LTMLL2 < LTMLL1)):
                    if LTM2Cycle == -1:
                        if max_LTMHH1_index > min_LTMLL1_index:
                            if LTM1Cycle == 1:
                                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), LTMLL2
                            else:
                                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL1, LTMLL2)
                        else:
                            LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
                    else:
                        if max_LTMHH1_index > min_LTMLL1_index:
                            LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
                        else:
                            if LTM1Cycle == -1:
                                LTMHH1, LTMLL1 = LTMHH2, min(LTMLL2, min_LTMLL1)
                            else:
                                LTMHH1, LTMLL1 = max(LTMHH1, LTMHH2), min(LTMLL2, min_LTMLL1)

                    LTM1Cycle, LTM1Range = LTM2Cycle, LTMHH1 - LTMLL1
                    LTMHH2, LTMLL2, LTM2Cycle, LTM2Range = np.nan, np.nan, np.nan, np.nan
                    LTM1_active, LTM2_active = True, False
                    if LTM2STM1_switch == 1:
                        LTM1STM1_switch = 1
                        LTM2STM1_switch = 0
                    elif LTM2STM2_switch == 1:
                        LTM1STM2_switch = 1
                        LTM2STM2_switch = 0
                    else:
                        LTM1LTM2_switch = 1
                else:
                    if not np.isnan(LTMHH2) and not np.isnan(LTMLL2) and np.isnan(LTM2Cycle) and np.isnan(LTM2Range):
                        LTM2Cycle = last_LTM2Cycle
                        LTM2Range = last_LTM2Range

 #           if j == 20169:
 #               print("10 | STM1Cycle: ", STM1Cycle)

            # Changes in STM2Cycle
            if STM2_active == 1:
                if high > STMHH2:
                    STMHH2 = high
                    if STM2Cycle == -1:
                        STM2Cycle = -1 if low < prev_low else 1
                    else: 
                        STM2Cycle = 1
                    STM2Range = STMHH1 - STMLL1
                    if STM1STM2_switch == 1:
                        STM1STM2_switch = 0
                    STM2_active = True
                elif low < STMLL2:
                    STMLL2 = low
                    if STM2Cycle == 1:
                        STM2Cycle = 1 if high < prev_high else -1
                    else: 
                        STM2Cycle = -1
                    STM2Range = STMHH2 - STMLL2
                    if STM1STM2_switch == 1:
                        STM1STM2_switch = 0
                    STM2_active = True
                else:
                    STM2Cycle = last_STM2Cycle
                    STM2Range = last_STM2Range

 #           if j == 20169:
 #               print("11 | STM1Cycle: ", STM1Cycle)

            # Initializing STM2
            if LTM1_active and STM1_active:
                if prev_STM1Cycle == -1:
                    if (high > prev_high) & (low >= prev_low) & (high <= STMHH1):
                        STMHH2, STMLL2 = high, STMLL1
                        STM2Cycle, STM2Range = 1, STMHH2 - STMLL2
                        STM2_active = True
                    else:
                        STM2Cycle = last_STM2Cycle
                        STM2Range = last_STM2Range
                if prev_STM1Cycle == 1:
                    if (low < prev_low) & (high <= prev_high) & (low >= STMLL1):
                        STMHH2, STMLL2 = STMHH1, low
                        STM2Cycle, STM2Range = -1, STMHH2 - STMLL2
                        STM2_active = True 
                    else:   
                        STM2Cycle = last_STM2Cycle
                        STM2Range = last_STM2Range

 #           if j == 20169:
 #               print("12 | STM1Cycle: ", STM1Cycle)

            if (STM2Range >= 0.25*STM1Range):
                STMHH1, STMLL1 = STMHH2, STMLL2
                STM1Cycle, STM1Range = STM2Cycle, STMHH1 - STMLL1
                STMHH2, STMLL2, STM2Cycle, STM2Range = np.nan, np.nan, np.nan, np.nan
                if not np.isnan(last_STM2Cycle):
                    STM1STM2_switch = 1
                STM1_active, STM2_active = True, False

 #           if j == 20169:
 #               print("13 | STM1Cycle: ", STM1Cycle)

            #Shifting all cycles when STM3 comes into place back to LTM1, LTM2, STM1, STM2
            if LTM1_active and STM1_active and STM2_active:
                if prev_STM2Cycle == -1:
                    if (high > prev_high) & (low >= prev_low) & (high <= STMHH2):
                        STMHH1, STMLL1 = max(STMHH1, STMHH2, high), min(STMLL1, STMLL2)
                        STM1Cycle, STM1Range = 1, STMHH1 - STMLL1
                        STMHH2, STMLL2 = np.nan, np.nan
                        STM2Cycle, STM2Range = np.nan, np.nan
                        STM1STM2_switch = 0
                        STM2_active = False
                if prev_STM2Cycle == 1:
                    if (low < prev_low) & (high <= prev_high) & (low >= STMLL1):
                        STMHH1, STMLL1 = max(STMHH1, STMHH2, high), min(STMLL1, STMLL2)
                        STM1Cycle, STM1Range = -1, STMHH1 - STMLL1
                        STMHH2, STMLL2 = np.nan, np.nan
                        STM2Cycle, STM2Range = np.nan, np.nan
                        STM1STM2_switch = 0
                        STM2_active = False

 #           if j == 20169:
 #               print("14 | STM1Cycle: ", STM1Cycle)

            if np.isnan(last_LTM1Cycle) and not np.isnan(LTM1Cycle):
                LTM1Position = close if LTM1Cycle == 1 else -1*close
                LTM1Qty = 10
            if (last_LTM1Cycle == 1 or last_LTM1Cycle == 0) and LTM1Cycle == -1:
                LTM1Position = -1*close
                LTM1PnL = close - last_LTM1Position
                LTM1Qty = 10
            if (last_LTM1Cycle == -1 or last_LTM1Cycle == 0) and LTM1Cycle == 1:
                LTM1Position = close
                LTM1PnL = -last_LTM1Position - close
                LTM1Qty = 10
            if (last_LTM1Cycle == LTM1Cycle):
                LTM1PnL = np.nan

            if np.isnan(last_STM1Cycle) and not np.isnan(STM1Cycle):
                STM1Position = -close if STM1Cycle == 1 else close
            if last_STM1Cycle == 1 and STM1Cycle == -1:
                STM1PnL = -last_STM1Position - close
                STM1Position = close
            if last_STM1Cycle == -1 and STM1Cycle == 1:
                STM1PnL = close - last_STM1Position
                STM1Position = -close

            if np.isnan(last_LTM2Cycle) and not np.isnan(LTM2Cycle):
                LTM2Position = -close if LTM2Cycle == 1 else close
            if last_LTM2Cycle == 1 and LTM2Cycle == -1:
                LTM2PnL = -last_LTM2Position - close
                LTM2Position = close
            if last_LTM2Cycle == -1 and LTM2Cycle == 1:
                LTM2PnL = close - last_LTM2Position
                LTM2Position = -close

            if np.isnan(last_STM2Cycle) and not np.isnan(STM2Cycle):
                STM2Position = -close if STM2Cycle == 1 else close
            if last_STM2Cycle == 1 and STM2Cycle == -1:
                STM2PnL = -last_STM2Position - close
                STM2Position = close
            if last_STM2Cycle == -1 and STM2Cycle == 1:
                STM2PnL = close - last_STM2Position
                STM2Position = -close
    
            if pd.isna(LTMHH2):
                LTM2Cycle, LTM2Range, LTM2STM1_switch, LTM2STM2_switch = np.nan, np.nan, 0, 0
            if pd.isna(STMHH1):
                STM1Cycle, STM1Range, STM1STM2_switch = np.nan, np.nan, 0
            if pd.isna(STMHH2):
                STM2Cycle, STM2Range = np.nan, np.nan

            if np.isnan(LTM1Cycle) and not np.isnan(last_LTM1Cycle):
                LTM1Position = close*-1*last_LTM1Cycle
                LTM1PnL = (close - last_LTM1Position) if last_LTM1Cycle == 1 else (-last_LTM1Position - close)
                LTM1Qty = 1
            if np.isnan(LTM2Cycle) and not np.isnan(last_LTM2Cycle):
                LTM2Position = close*last_LTM2Cycle
                LTM2PnL = (close - last_LTM2Position) if last_LTM2Cycle == -1 else (-last_LTM2Position - close)
            if np.isnan(STM1Cycle) and not np.isnan(last_STM1Cycle):
                STM1Position = close*last_STM1Cycle
                STM1PnL = (close - last_STM1Position) if last_STM1Cycle == -1 else (-last_STM1Position - close)
            if np.isnan(STM2Cycle) and not np.isnan(last_STM2Cycle):
                STM2Position = close*last_STM2Cycle
                STM2PnL = (close - last_STM2Position) if last_STM2Cycle == -1 else (-last_STM2Position - close)

            if np.isnan(LTM1Cycle) and (last_LTM1Cycle != double_last_LTM1Cycle):
                LTM1Position = np.nan
                LTM1Qty = np.nan
            if np.isnan(LTM2Cycle) and (last_LTM2Cycle != double_last_LTM2Cycle):
                LTM2Position = np.nan
            if np.isnan(STM1Cycle) and (last_STM1Cycle != double_last_STM1Cycle):
                STM1Position = np.nan
            if np.isnan(STM2Cycle) and (last_STM2Cycle != double_last_STM2Cycle):
                STM2Position = np.nan

 #           if current_date != next_date:
 #               if LTM1Cycle == -1:
 #                   LTM1PnL = -LTM1Position - close
 #                   LTM1Position = close
 #                   LTM1Quantity = 10
 #               elif LTM1Cycle == 1:
 #                   LTM1PnL = close - LTM1Position
 #                   LTM1Position = -1*close
 #                   LTM1Quantity = 10
 #               if LTM2Cycle == 1:
 #                   LTM2PnL = -LTM2Position - close
 #                   LTM2Position = close
 #               elif LTM2Cycle == -1:
 #                   LTM2PnL = close - LTM2Position
 #                   LTM2Position = -1*close
 #               if STM1Cycle == 1:
 #                   STM1PnL = -STM1Position - close
 #                   STM1Position = close
 #               elif STM1Cycle == -1:
 #                   STM1PnL = close - STM1Position
 #                   STM1Position = -1*close
 #               if STM2Cycle == 1:
 #                   STM2PnL = -STM2Position - close
 #                   STM2Position = close
 #               elif STM2Cycle == -1:
 #                   STM2PnL = close - STM2Position
 #                   STM2Position = -1*close

        if LTMLL1 < min_LTMLL1:
            min_LTMLL1, min_LTMLL1_index = LTMLL1, index+1
        if LTMHH1 > max_LTMHH1:
            max_LTMHH1, max_LTMHH1_index = LTMHH1, index+1

        double_last_LTM1Cycle, double_last_LTM2Cycle, double_last_STM1Cycle, double_last_STM2Cycle = last_LTM1Cycle, last_LTM2Cycle, last_STM1Cycle, last_STM2Cycle

        if (LTM1Position != last_LTM1Position) and (current_date == prev_date):
            if LTM1Position > 0:
                LTM1PNL = (-last_LTM1Position - close)*last_LTM1Quantity
            else:
                LTM1PNL = (close - last_LTM1Position)*last_LTM1Quantity
            LTM1Quantity = 10
            min_point, max_point = np.inf, 0
        else:
            if np.isnan(partialQuantity) or (partialQuantity == 0):
                LTM1Quantity = last_LTM1Quantity
                MaxProfit = last_MaxProfit
            else:
                if LTM1Cycle == close_open:
                    if LTM1Cycle == -1:
                        if close <= min_point and (ZScoreLTM1CPnL > -0.9 or (last_LTM1CumPNL < 0 and ~np.isnan(ZScoreLTM1CPnL))):
                            min_point = close
                            MaxProfit = min_point
                            if last_LTM1Quantity != 0:
                                LTM1PNL = (-LTM1Position - close)*partialQuantity
                            LTM1Quantity = last_LTM1Quantity - partialQuantity
                        else:
                            LTM1Quantity = last_LTM1Quantity
                            MaxProfit = last_MaxProfit
                    elif LTM1Cycle == 1:
                        if close >= max_point and (ZScoreLTM1CPnL > -0.9 or (last_LTM1CumPNL < 0 and ~np.isnan(ZScoreLTM1CPnL))):
                            max_point = close
                            MaxProfit = max_point
                            if last_LTM1Quantity != 0:
                                LTM1PNL = (close - LTM1Position)*partialQuantity
                            LTM1Quantity = last_LTM1Quantity - partialQuantity
                        else:
                            LTM1Quantity = last_LTM1Quantity
                            MaxProfit = last_MaxProfit
                else:
                    LTM1Quantity = last_LTM1Quantity
                    MaxProfit = last_MaxProfit
            LTM1Quantity = np.maximum(0, LTM1Quantity)
        
        if np.isnan(LTM1PNL):
            LTM1CumPNL = last_LTM1CumPNL
        else:
            if np.isnan(last_LTM1CumPNL):
                LTM1CumPNL = LTM1PNL
            else:
                LTM1CumPNL = LTM1PNL + last_LTM1CumPNL

        if (current_date != prev_date):
            LTM1CumPNL = 0

        if LTM1PnL == 0:
            LTM1PnL = np.nan
        
        if not np.isnan(LTM1PnL):
            LTM1CPnL = np.nan

        new_row[offset + 12:offset + 85] = [
            round(value, 2) if isinstance(value, (int, float)) else value
            for value in [session, sessionBar, LTMHH1, LTMLL1, LTM1Cycle, LTM1Range, LTM1Position, LTM1PnL,
                          LTMHH2, LTMLL2, LTM2Cycle, LTM2Range, LTM2Position,
                          STMHH1, STMLL1, STM1Cycle, STM1Range, STM1Position,
                          STMHH2, STMLL2, STM2Cycle, STM2Range, STM2Position, 
                          LTM1_active, LTM2_active, STM1_active, STM2_active,
                          LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch,
                          prev_high, prev_low, prev_LTM1Cycle, prev_LTM1Range, prev_LTM2Cycle, prev_LTM2Range,
                          prev_STM1Cycle, prev_STM1Range, prev_STM2Cycle, prev_STM2Range,
                          double_last_LTM1Cycle, double_last_LTM2Cycle, double_last_STM1Cycle, double_last_STM2Cycle,
                          min_LTMLL1, max_LTMHH1, min_LTMLL1_index, max_LTMHH1_index, LTM2PnL, STM1PnL, STM2PnL,
                          close_open, range_price, meanRange, sumofsquaresRange, stdRange, ZScoreRange, LTM1CPnL, meanLTM1CPnL,
                          sumofsquaresLTM1CPnL, stdLTM1CPnL, ZScoreLTM1CPnL, ZscoreChange, partialQuantity, LTM1Quantity,
                          max_point, min_point, MaxProfit, LTM1PNL, LTM1CumPNL]
        ]
    
    return new_row 
"""
if LTM1_active == True:
    if high > LTMHH1:
        LTMHH1 = high
        if LTM1Cycle[int(prev_bar[i])] == 0:
            if LTM1Cycle[i] == -1:
                LTM1Cycle[i] = 0
            else: 
                LTM1Cycle[i] = 1
        else:
            if LTM1Cycle[i] == -1:
                if low[i] < low[int(prev_bar[i])]:
                    LTM1Cycle[i] = -1
                else:
                    LTM1Cycle[i] = 1
            else: 
                LTM1Cycle[i] = 1
        LTM1Range[i] = LTMHH1 - LTMLL1
        LTM2_active, STM1_active, STM2_active = False, False, False
        LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        if LTM1Cycle[i-1] != LTM1Cycle[i]:
            LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
        LTM2Cycle[i], LTM2Range[i], STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    elif low[i] < LTMLL1:
        LTMLL1 = low[i]
        if LTM1Cycle[int(prev_bar[i])] == 0:
            if LTM1Cycle[i] == 1:
                LTM1Cycle[i] = 0
            else: 
                LTM1Cycle[i] = -1
        else:
            if LTM1Cycle[i] == 1:
                if high[i] < high[int(prev_bar[i])]:
                    LTM1Cycle[i] = 1
                else:
                    LTM1Cycle[i] = -1
            else: 
                LTM1Cycle[i] = -1
        LTM1Range[i] = LTMHH1 - LTMLL1
        LTM2_active, STM1_active, STM2_active = False, False, False
        LTMHH2, LTMLL2, STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        if LTM1Cycle[i-1] != LTM1Cycle[i]:
            LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0, 0, 0, 0
        LTM2Cycle[i], LTM2Range[i], STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    else:
        LTM1Cycle[i] = LTM1Cycle[i-1]
        LTM1Range[i] = LTM1Range[i-1]

    # Changes in STM1Cycle
    if STM1_active == True:
    if high[i] > STMHH1:
        STMHH1 = high[i]
        if STM1Cycle[i] == -1:
            STM1Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
        else: 
            STM1Cycle[i] = 1
        STM1Range[i] = STMHH1 - STMLL1
        STM1_active, STM2_active = True, False
        STMHH2, STMLL2 = np.nan, np.nan
        STM2Cycle[i], STM2Range[i] = np.nan, np.nan
        if STM1Cycle[i-1] != STM1Cycle[i]:
            STM1STM2_switch = 0
    elif low[i] < STMLL1:
        STMLL1 = low[i]
        if STM1Cycle[i] == 1:
            STM1Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
        else: 
            STM1Cycle[i] = -1
        STM1Range[i] = STMHH1 - STMLL1
        STM2_active, STM2_active = True, False
        STMHH2, STMLL2 = np.nan, np.nan
        STM2Cycle[i], STM2Range[i] = np.nan, np.nan
        if STM1Cycle[i-1] != STM1Cycle[i]:
            STM1STM2_switch = 0
    else:
        STM1Cycle[i] = STM1Cycle[i-1]
        STM1Range[i] = STM1Range[i-1]

    # Initiating STM1 when LTM2 does not exist
    if (LTM1Cycle[int(prev_bar[i])] == -1) and (LTM2_active == False) and (STM1_active == False):
    if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= LTMHH1):
        STMHH1, STMLL1 = high[i], LTMLL1
        STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
        STM1_active, STM2_active = True, False
        STM1STM2_switch = 0
    else:
        STM1Cycle[i] = STM1Cycle[i-1]
        STM1Range[i] = STM1Range[i-1]

    if (LTM1Cycle[int(prev_bar[i])] == 1) and (LTM2_active == False) and (STM1_active == False):
    if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= LTMLL1):
        STMHH1, STMLL1 = LTMHH1, low[i]
        STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
        STM1_active, STM2_active = True, False
        STM1STM2_switch = 0
    else:
        STM1Cycle[i] = STM1Cycle[i-1]
        STM1Range[i] = STM1Range[i-1]

    # Initiating STM1 when LTM2 does exist
    if (LTM2Cycle[int(prev_bar[i])] == -1) and (LTM2_active == True) and (STM2_active == False):
    if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= LTMHH2):
        STMHH1, STMLL1 = high[i], LTMLL2
        STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
        STM1_active, STM2_active = True, False
        STM1STM2_switch = 0
    else:
        STM1Cycle[i] = STM1Cycle[i-1]
        STM1Range[i] = STM1Range[i-1]

    if (LTM2Cycle[int(prev_bar[i])] == 1) and (LTM2_active == True) and (STM2_active == False):
    if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= LTMLL2):
        STMHH1, STMLL1 = LTMHH2, low[i]
        STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
        STM1_active, STM2_active = True, False
        STM1STM2_switch = 0
    else:
        STM1Cycle[i] = STM1Cycle[i-1]
        STM1Range[i] = STM1Range[i-1]

    #Changes in LTM2 
    if LTM2_active == True:
    if high[i] > LTMHH2:
        LTMHH2 = high[i]
        if LTM2Cycle[i] == -1:
            LTM2Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
        else: 
            LTM2Cycle[i] = 1
        LTM2Range[i] = LTMHH2 - LTMLL2
        LTM2_active, STM1_active, STM2_active = True, False, False
        STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
        STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
        if LTM2Cycle[i-1] != LTM2Cycle[i]:
            LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
    elif low[i] < LTMLL2:
        LTMLL2 = low[i]
        if LTM2Cycle[i] == 1:
            LTM2Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
        else: 
            LTM2Cycle[i] = -1
        LTM2Range[i] = LTMHH2 - LTMLL2
        LTM2_active, STM1_active, STM2_active = True, False, False
        STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
        STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
        if LTM2Cycle[i-1] != LTM2Cycle[i]:
            LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch = 0, 0, 0
    else:
        LTM2Cycle[i] = LTM2Cycle[i-1]
        LTM2Range[i] = LTM2Range[i-1]

    # Initializing LTM2
    # Converting STM1 to LTM1 when it crosses 50%

    if (STM1Range[i] >= 0.25*LTM1Range[i]):
    if STM1Cycle[i] == 1:
        LTMHH2, LTMLL2 = STMHH1, min(LTMLL1, STMLL1)
    elif STM1Cycle[i] == -1:
        LTMHH2, LTMLL2 = max(LTMHH1, STMHH1), STMLL1
    LTM2Cycle[i], LTM2Range[i] = STM1Cycle[i], LTMHH2 - LTMLL2
    STMHH1, STMLL1, STMHH2, STMLL2 = np.nan, np.nan, np.nan, np.nan
    STM1Cycle[i], STM1Range[i], STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
    LTM2_active, STM1_active, STM2_active = True, False, False
    if STM1STM2_switch == 1:
        LTM2STM2_switch = 1
        STM1STM2_switch = 0
        LTM2STM1_switch = 0
    else:
        if not np.isnan(STM1Cycle[i-1]):
            LTM2STM1_switch = 1

    # Converting LTM2 to LTM1 when it exceeds range of LTM1
    if LTMHH1 and LTMLL1 and LTMHH2 and LTMLL2:
    if (LTM2Range[i] >= 0.5*LTM1Range[i]) | (((LTMHH2 == LTMHH1) and (LTMLL2 == LTMLL1)) | (LTMHH2 > LTMHH1) | (LTMLL2 < LTMLL1)):
        if LTM2Cycle[i] == -1:
            if max_LTMHH1_index > min_LTMLL1_index:
                if LTM1Cycle[i] == 1:
                    LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), LTMLL2
                else:
                    LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL1, LTMLL2)
            else:
                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
        else:
            if max_LTMHH1_index > min_LTMLL1_index:
                LTMHH1, LTMLL1 = max(LTMHH2, max_LTMHH1), min(LTMLL2, min_LTMLL1)
            else:
                if LTM1Cycle[i] == -1:
                    LTMHH1, LTMLL1 = LTMHH2, min(LTMLL2, min_LTMLL1)
                else:
                    LTMHH1, LTMLL1 = max(LTMHH1, LTMHH2), min(LTMLL2, min_LTMLL1)

        LTM1Cycle[i], LTM1Range[i] = LTM2Cycle[i], LTMHH1 - LTMLL1
        LTMHH2, LTMLL2, LTM2Cycle[i], LTM2Range[i] = np.nan, np.nan, np.nan, np.nan
        LTM1_active, LTM2_active = True, False
        if LTM2STM1_switch == 1:
            LTM1STM1_switch = 1
            LTM2STM1_switch = 0
        elif LTM2STM2_switch == 1:
            LTM1STM2_switch = 1
            LTM2STM2_switch = 0
        else:
            LTM1LTM2_switch = 1
    else:
        if not np.isnan(LTMHH2) and not np.isnan(LTMLL2) and np.isnan(LTM2Cycle[i]) and np.isnan(LTM2Range[i]):
            LTM2Cycle[i] = LTM2Cycle[i-1]
            LTM2Range[i] = LTM2Range[i-1]

    # Changes in STM2Cycle
    if STM2_active == True:
    if high[i] > STMHH2:
        STMHH2 = high[i]
        if STM2Cycle[i] == -1:
            STM2Cycle[i] = -1 if low[i] < low[int(prev_bar[i])] else 1
        else: 
            STM2Cycle[i] = 1
        STM2Range[i] = STMHH1 - STMLL1
        if STM1STM2_switch == 1:
            STM1STM2_switch = 0
        STM2_active = True
    elif low[i] < STMLL2:
        STMLL2 = low[i]
        if STM2Cycle[i] == 1:
            STM2Cycle[i] = 1 if high[i] < high[int(prev_bar[i])] else -1
        else: 
            STM2Cycle[i] = -1
        STM2Range[i] = STMHH2 - STMLL2
        if STM1STM2_switch == 1:
            STM1STM2_switch = 0
        STM2_active = True
    else:
        STM2Cycle[i] = STM2Cycle[i-1]
        STM2Range[i] = STM2Range[i-1]

    # Initializing STM2
    if LTM1_active and STM1_active:
    if STM1Cycle[int(prev_bar[i])] == -1:
        if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= STMHH1):
            STMHH2, STMLL2 = high[i], STMLL1
            STM2Cycle[i], STM2Range[i] = 1, STMHH2 - STMLL2
            STM2_active = True
        else:
            STM2Cycle[i] = STM2Cycle[i-1]
            STM2Range[i] = STM2Range[i-1]
    if STM1Cycle[int(prev_bar[i])] == 1:
        if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= STMLL1):
            STMHH2, STMLL2 = STMHH1, low[i]
            STM2Cycle[i], STM2Range[i] = -1, STMHH2 - STMLL2
            STM2_active = True 
        else:   
            STM2Cycle[i] = STM2Cycle[i-1]
            STM2Range[i] = STM2Range[i-1]

    if (STM2Range[i] >= 0.25*STM1Range[i]):
    STMHH1, STMLL1 = STMHH2, STMLL2
    STM1Cycle[i], STM1Range[i] = STM2Cycle[i], STMHH1 - STMLL1
    STMHH2, STMLL2, STM2Cycle[i], STM2Range[i] = np.nan, np.nan, np.nan, np.nan
    if not np.isnan(STM2Cycle[i-1]):
        STM1STM2_switch = 1
    STM1_active, STM2_active = True, False

    #Shifting all cycles when STM3 comes into place back to LTM1, LTM2, STM1, STM2

    if LTM1_active and STM1_active and STM2_active:
    if STM2Cycle[int(prev_bar[i])] == -1:
        if (high[i] > high[int(prev_bar[i])]) & (low[i] >= low[int(prev_bar[i])]) & (high[i] <= STMHH2):
            STMHH1, STMLL1 = max(STMHH1, STMHH2, high[i]), min(STMLL1, STMLL2)
            STM1Cycle[i], STM1Range[i] = 1, STMHH1 - STMLL1
            STMHH2, STMLL2 = np.nan, np.nan
            STM2Cycle[i], STM2Range[i] = np.nan, np.nan
            STM1STM2_switch = 0
            STM2_active = False
    if STM2Cycle[int(prev_bar[i])] == 1:
        if (low[i] < low[int(prev_bar[i])]) & (high[i] <= high[int(prev_bar[i])]) & (low[i] >= STMLL1):
            STMHH1, STMLL1 = max(STMHH1, STMHH2, high[i]), min(STMLL1, STMLL2)
            STM1Cycle[i], STM1Range[i] = -1, STMHH1 - STMLL1
            STMHH2, STMLL2 = np.nan, np.nan
            STM2Cycle[i], STM2Range[i] = np.nan, np.nan
            STM1STM2_switch = 0
            STM2_active = False

    if np.isnan(LTM1Cycle[i-1]) and not np.isnan(LTM1Cycle[i]):
    LTM1Pos = close[i] if LTM1Cycle[i] == 1 else -1*close[i]
    LTM1Qty = 10
    if (LTM1Cycle[i-1] == 1 or LTM1Cycle[i-1] == 0) and LTM1Cycle[i] == -1:
    LTM1Pos = -1*close[i]
    LTM1PnL[i] = close[i] - LTM1Position[i-1]
    LTM1Qty = 10
    if (LTM1Cycle[i-1] == -1 or LTM1Cycle[i-1] == 0)  and LTM1Cycle[i] == 1:
    LTM1Pos = close[i]
    LTM1PnL[i] = -LTM1Position[i-1] - close[i]
    LTM1Qty = 10

    if np.isnan(STM1Cycle[i-1]) and not np.isnan(STM1Cycle[i]):
    STM1Pos = -close[i] if STM1Cycle[i] == 1 else close[i]
    STM1Qty = 1
    if STM1Cycle[i-1] == 1 and STM1Cycle[i] == -1:
    STM1Pos = close[i]
    STM1PnL[i] = -STM1Position[i-1] - close[i]
    STM1Qty = 1
    if STM1Cycle[i-1] == -1 and STM1Cycle[i] == 1:
    STM1Pos = -close[i]
    STM1PnL[i] = close[i] - STM1Position[i-1]
    STM1Qty = 1

    if np.isnan(LTM2Cycle[i-1]) and not np.isnan(LTM2Cycle[i]):
    LTM2Pos = -close[i] if LTM2Cycle[i] == 1 else close[i]
    LTM2Qty = 1
    if LTM2Cycle[i-1] == 1 and LTM2Cycle[i] == -1:
    LTM2Pos = close[i]
    LTM2PnL[i] = -LTM2Position[i-1] - close[i]
    LTM2Qty = 1
    if LTM2Cycle[i-1] == -1 and LTM2Cycle[i] == 1:
    LTM2Pos = -close[i]
    LTM2PnL[i] = close[i] - LTM2Position[i-1]
    LTM2Qty = 1

    if np.isnan(STM2Cycle[i-1]) and not np.isnan(STM2Cycle[i]):
    STM2Pos = -close[i] if STM2Cycle[i] == 1 else close[i]
    STM2Qty = 1
    if STM2Cycle[i-1] == 1 and STM2Cycle[i] == -1:
    STM2Pos = close[i]
    STM2PnL[i] = -STM2Position[i-1] - close[i]
    STM2Qty = 1
    if STM2Cycle[i-1] == -1 and STM2Cycle[i] == 1:
    STM2Pos = -close[i]
    STM2PnL[i] = close[i] - STM2Position[i-1]
    STM2Qty = 1

    if pd.isna(LTMHH2):
    LTM2Cycle[i], LTM2Range[i], LTM2STM1_switch, LTM2STM2_switch, LTM2QTY[i] = np.nan, np.nan, 0, 0, np.nan
    if pd.isna(STMHH1):
    STM1Cycle[i], STM1Range[i], STM1STM2_switch, STM1QTY[i] = np.nan, np.nan, 0, np.nan
    if pd.isna(STMHH2):
    STM2Cycle[i], STM2Range[i], STM2QTY[i] = np.nan, np.nan, np.nan

    if np.isnan(LTM1Cycle[i]) and not np.isnan(LTM1Cycle[i-1]):
    LTM1Pos = close[i]*-1*LTM1Cycle[i-1]
    LTM1PnL[i] = (close[i] - LTM1Position[i-1]) if LTM1Cycle[i-1] == 1 else (-LTM1Position[i-1] - close[i])
    LTM1Qty = 1
    if np.isnan(LTM2Cycle[i]) and not np.isnan(LTM2Cycle[i-1]):
    LTM2Pos = close[i]*LTM2Cycle[i-1]
    LTM2PnL[i] = (close[i] - LTM2Position[i-1]) if LTM2Cycle[i-1] == -1 else (-LTM2Position[i-1] - close[i])
    LTM2Qty = 1
    if np.isnan(STM1Cycle[i]) and not np.isnan(STM1Cycle[i-1]):
    STM1Pos = close[i]*STM1Cycle[i-1]
    STM1PnL[i] = (close[i] - STM1Position[i-1]) if STM1Cycle[i-1] == -1 else (-STM1Position[i-1] - close[i])
    STM1Qty = 1
    if np.isnan(STM2Cycle[i]) and not np.isnan(STM2Cycle[i-1]):
    STM2Pos = close[i]*STM2Cycle[i-1]
    STM2PnL[i] = (close[i] - STM2Position[i-1]) if STM2Cycle[i-1] == -1 else (-STM2Position[i-1] - close[i])
    STM2Qty = 1

    if np.isnan(LTM1Cycle[i]) and (LTM1Cycle[i-1] != LTM1Cycle[i-2]):
    LTM1Pos = None
    LTM1Qty = np.nan
    if np.isnan(LTM2Cycle[i]) and (LTM2Cycle[i-1] != LTM2Cycle[i-2]):
    LTM2Pos = None
    LTM2Qty = np.nan
    if np.isnan(STM1Cycle[i]) and (STM1Cycle[i-1] != STM1Cycle[i-2]):
    STM1Pos = None
    STM1Qty = np.nan
    if np.isnan(STM2Cycle[i]) and (STM2Cycle[i-1] != STM2Cycle[i-2]):
    STM2Pos = None
    STM2Qty = 1

    LTM1Position[i], LTM2Position[i], STM1Position[i], STM2Position[i] = LTM1Pos, LTM2Pos, STM1Pos, STM2Pos

    if ((LTM1Cycle[i] == 1 and LTM1Cycle[i-1] == -1) or (LTM1Cycle[i] == -1 and LTM1Cycle[i-1] == 1)) or (np.isnan(LTM1Cycle[i]) and not np.isnan(LTM1Cycle[i-1])) and not sessionBar[i]:
    LTM1Cycle_min, LTM1Cycle_max = min(LTM1Cycle_min, LTM1Range[i-1]), max(LTM1Cycle_max, LTM1Range[i-1])
    if ((LTM2Cycle[i] == 1 and LTM2Cycle[i-1] == -1) or (LTM2Cycle[i] == -1 and LTM2Cycle[i-1] == 1)) or (np.isnan(LTM2Cycle[i]) and not np.isnan(LTM2Cycle[i-1])) and not sessionBar[i]:
    LTM2Cycle_min, LTM2Cycle_max = min(LTM2Cycle_min, LTM2Range[i-1]), max(LTM2Cycle_max, LTM2Range[i-1])
    if ((STM1Cycle[i] == 1 and STM1Cycle[i-1] == -1) or (STM1Cycle[i] == -1 and STM1Cycle[i-1] == 1)) or (np.isnan(STM1Cycle[i]) and not np.isnan(STM1Cycle[i-1])) and not sessionBar[i]:
    STM1Cycle_min, STM1Cycle_max = min(STM1Cycle_min, STM1Range[i-1]), max(STM1Cycle_max, STM1Range[i-1])
    if ((STM2Cycle[i] == 1 and STM2Cycle[i-1] == -1) or (STM2Cycle[i] == -1 and STM2Cycle[i-1] == 1)) or (np.isnan(STM2Cycle[i]) and not np.isnan(STM2Cycle[i-1])) and not sessionBar[i]:
    STM2Cycle_min, STM2Cycle_max = min(STM2Cycle_min, STM2Range[i-1]), max(STM2Cycle_max, STM2Range[i-1])

    if i < len(df1)-1:
    if date[i] != date[i+1]:
        LTM1Pos, LTM2Pos, STM1Pos, STM2Pos = None, None, None, None
        if LTM1Cycle[i] == -1:
            LTM1PnL[i] = -LTM1Position[i] - close[i]
            LTM1Position[i] = close[i]
            LTM1Qty = 10
        elif LTM1Cycle[i] == 1:
            LTM1PnL[i] = close[i] - LTM1Position[i]
            LTM1Position[i] = -1*close[i]
            LTM1Qty = 10
        if LTM2Cycle[i] == 1:
            LTM2PnL[i] = -LTM2Position[i] - close[i]
            LTM2Position[i] = close[i]
            LTM2Qty = 1
        elif LTM2Cycle[i] == -1:
            LTM2PnL[i] = close[i] - LTM2Position[i]
            LTM2Position[i] = -1*close[i]
            LTM2Qty = 1
        if STM1Cycle[i] == 1:
            STM1PnL[i] = -STM1Position[i] - close[i]
            STM1Position[i] = close[i]
            STM1Qty = 1
        elif STM1Cycle[i] == -1:
            STM1PnL[i] = close[i] - STM1Position[i]
            STM1Position[i] = -1*close[i]
            STM1Qty = 1
        if STM2Cycle[i] == 1:
            STM2PnL[i] = -STM2Position[i] - close[i]
            STM2Position[i] = close[i]
            STM2Qty = 1
        elif STM2Cycle[i] == -1:
            STM2PnL[i] = close[i] - STM2Position[i]
            STM2Position[i] = -1*close[i]
            STM2Qty = 1

    if LTMLL1 < min_LTMLL1:
    min_LTMLL1, min_LTMLL1_index = LTMLL1, i
    if LTMHH1 > max_LTMHH1:
    max_LTMHH1, max_LTMHH1_index = LTMHH1, i

    LTM1QTY[i], LTM2QTY[i], STM1QTY[i], STM2QTY[i] = LTM1Qty, LTM2Qty, STM1Qty, STM2Qty
    LTM1CycleMin_array[i], LTM1CycleMax_array[i], LTM2CycleMin_array[i], LTM2CycleMax_array[i] = LTM1Cycle_min, LTM1Cycle_max, LTM2Cycle_min, LTM2Cycle_max
    STM1CycleMin_array[i], STM1CycleMax_array[i], STM2CycleMin_array[i], STM2CycleMax_array[i] = STM1Cycle_min, STM1Cycle_max, STM2Cycle_min, STM2Cycle_max

    if np.isfinite(LTM1CycleMin_array[i]) and (LTM1CycleMax_array[i] != 0) and ((LTM1CycleMax_array[i] - LTM1CycleMin_array[i]) != 0):
    LTM1Norm_array[i] = ((LTM1Range[i] - LTM1CycleMin_array[i])/(LTM1CycleMax_array[i] - LTM1CycleMin_array[i])).round(2)
    LTM1Norm_array[i] = min(LTM1Norm_array[i], 1)
    LTM1Norm_array[i] = max(LTM1Norm_array[i], -1)
    if np.isfinite(LTM2CycleMin_array[i]) and (LTM2CycleMax_array[i] != 0) and ((LTM2CycleMax_array[i] - LTM2CycleMin_array[i]) != 0):
    LTM2Norm_array[i] =  ((LTM2Range[i] - LTM2CycleMin_array[i])/(LTM2CycleMax_array[i] - LTM2CycleMin_array[i])).round(2)
    LTM2Norm_array[i] = min(LTM2Norm_array[i], 1)
    LTM2Norm_array[i] = max(LTM2Norm_array[i], -1)
    if np.isfinite(STM1CycleMin_array[i]) and (STM1CycleMax_array[i] != 0) and ((STM1CycleMax_array[i] - STM1CycleMin_array[i]) != 0):
    STM1Norm_array[i] = ((STM1Range[i] - STM1CycleMin_array[i])/(STM1CycleMax_array[i] - STM1CycleMin_array[i])).round(2)
    STM1Norm_array[i] = min(STM1Norm_array[i], 1)
    STM1Norm_array[i] = max(STM1Norm_array[i], -1)
    if np.isfinite(STM2CycleMin_array[i]) and (STM2CycleMax_array[i] != 0) and ((STM2CycleMax_array[i] - STM2CycleMin_array[i]) != 0):
    STM2Norm_array[i] = ((STM2Range[i] - STM2CycleMin_array[i])/(STM2CycleMax_array[i] - STM2CycleMin_array[i])).round(2)
    STM2Norm_array[i] = min(STM2Norm_array[i], 1)
    STM2Norm_array[i] = max(STM2Norm_array[i], -1)

    LTMHH1_array[i], LTMLL1_array[i], LTMHH2_array[i], LTMLL2_array[i] = LTMHH1, LTMLL1, LTMHH2, LTMLL2
    STMHH1_array[i], STMLL1_array[i], STMHH2_array[i], STMLL2_array[i] = STMHH1, STMLL1, STMHH2, STMLL2

    LTM1LTM2_switch_array[i], LTM1STM1_switch_array[i], LTM1STM2_switch_array[i], LTM2STM1_switch_array[i], LTM2STM2_switch_array[i], STM1STM2_switch_array[i] = LTM1LTM2_switch, LTM1STM1_switch, LTM1STM2_switch, LTM2STM1_switch, LTM2STM2_switch, STM1STM2_switch  

def calculate_live_indicators(new_row, prev_row, intervals, period, af_initial1, af_increment1, af_maximum1, af_initial2, af_increment2, af_maximum2, element):
    for i, interval in enumerate(intervals):
        offset = i * element
        new_group, prev_group = new_row[offset + 7], prev_row[offset + 7]
        prev_open = prev_row[offset + 53] if new_group == prev_group else prev_row[offset + 2]
        prev_close = prev_row[offset + 13] if new_group == prev_group else prev_row[offset + 5]
        prev_low = prev_row[offset + 37] if new_group == prev_group else prev_row[offset + 4]
        prev_high = prev_row[offset + 38] if new_group == prev_group else prev_row[offset + 3]
        prev_sar1 = prev_row[offset + 41] if new_group == prev_group else prev_row[offset + 44]
        prev_sar2 = prev_row[offset + 48] if new_group == prev_group else prev_row[offset + 51]
        prev_date = prev_row[offset + 79] if new_group == prev_group else prev_row[0]
        current_date = new_row[0]
        session = current_date != prev_date
        open_price, high, low, close = new_row[offset + 2], new_row[offset + 3], new_row[offset + 4], new_row[offset + 5]
        TR = max(high - low, abs(high - prev_close), abs(low - prev_close))
        first_TR = prev_row[offset + 15] if new_group == prev_group else (prev_row[offset + 16][0])
        if new_group == prev_group:
            prev_row[offset + 16][-1] = TR
        else:
            prev_row[offset + 16].pop(0)
        last_TRS = prev_row[offset + 16]
        initial_sum_TR = prev_row[offset + 17] if new_group == prev_group else (prev_row[offset + 17] - first_TR + prev_row[offset + 14])
        sum_TR = (initial_sum_TR + TR)

        ATR = sum_TR / period

        trends = {
            1: prev_row[offset + 23],
            2: prev_row[offset + 29],
            3: prev_row[offset + 35],
        }
        prev_lower_upper = {
            1: (prev_row[offset + 20] if new_group == prev_group else prev_row[offset + 19], prev_row[offset + 22] if new_group == prev_group else prev_row[offset + 21]),
            2: (prev_row[offset + 26] if new_group == prev_group else prev_row[offset + 25], prev_row[offset + 28] if new_group == prev_group else prev_row[offset + 27]),
            3: (prev_row[offset + 32] if new_group == prev_group else prev_row[offset + 31], prev_row[offset + 34] if new_group == prev_group else prev_row[offset + 33]),
        }
        
        lower_bands = {}
        upper_bands = {}
        supertrends = {}

        for n in range(1, 4):
            lower_band = (high + low) / 2 - (n * ATR)
            upper_band = (high + low) / 2 + (n * ATR)
            
            trend = (
                1 if close > prev_lower_upper[n][1] else
                -1 if close < prev_lower_upper[n][0] else
                trends[n]
            )
            
            if trend == 1 and lower_band < prev_lower_upper[n][0] and prev_row[0] == new_row[0]:
                lower_band = prev_lower_upper[n][0]
            if trend == -1 and upper_band > prev_lower_upper[n][1] and prev_row[0] == new_row[0]:
                upper_band = prev_lower_upper[n][1]
            
            lower_bands[n] = lower_band
            upper_bands[n] = upper_band
            supertrends[n] = lower_band if trend == 1 else upper_band
            
            trends[n] = trend

        new_row[offset + 13:offset + 37] = [
            round(value, 2) if isinstance(value, (int, float)) else value
            for value in [
                prev_close, TR, first_TR, last_TRS, initial_sum_TR, sum_TR, 
                lower_bands[1], prev_lower_upper[1][0], upper_bands[1], prev_lower_upper[1][1], trends[1], supertrends[1],
                lower_bands[2], prev_lower_upper[2][0], upper_bands[2], prev_lower_upper[2][1], trends[2], supertrends[2],
                lower_bands[3], prev_lower_upper[3][0], upper_bands[3], prev_lower_upper[3][1], trends[3], supertrends[3]
            ]
        ]

        return new_row

def calculate_live_indicators(new_row, prev_row, intervals, period, af_initial1, af_increment1, af_maximum1, af_initial2, af_increment2, af_maximum2, element):
    for i, interval in enumerate(intervals):
        offset = i * element
        new_group, prev_group = new_row[offset + 8], prev_row[offset + 8]
        prev_open = prev_row[offset + 47] if new_group == prev_group else prev_row[offset + 2]
        prev_close = prev_row[offset + 9] if new_group == prev_group else prev_row[offset + 5]
        prev_low = prev_row[offset + 37] if new_group == prev_group else prev_row[offset + 4]
        prev_high = prev_row[offset + 38] if new_group == prev_group else prev_row[offset + 3]
        prev_sar1 = prev_row[offset + 35] if new_group == prev_group else prev_row[offset + 43]
        prev_sar2 = prev_row[offset + 36] if new_group == prev_group else prev_row[offset + 44]
        prev_date = prev_row[offset + 88] if new_group == prev_group else prev_row[0]
        current_date = new_row[0]
        session = current_date != prev_date 
        open_price, high, low, close = new_row[offset + 2], new_row[offset + 3], new_row[offset + 4], new_row[offset + 5]
        TR = max(high - low, abs(high - prev_close), abs(low - prev_close)) if not session else prev_row[offset+12]
        sum_TR = (prev_row[offset + 10] - prev_row[offset + 11] + TR if new_group != prev_group else (
            prev_row[offset + 10] - prev_row[offset + 12] + TR
        )) if not session else prev_row[offset+10]

        ATR = sum_TR / period
        
        trends = {
            1: prev_row[offset + 25],
            2: prev_row[offset + 26],
            3: prev_row[offset + 27],
        }
        prev_lower_upper = {
            1: (prev_row[offset + 19] if new_group == prev_group else prev_row[offset + 13], prev_row[offset + 20] if new_group == prev_group else prev_row[offset + 14]),
            2: (prev_row[offset + 21] if new_group == prev_group else prev_row[offset + 15], prev_row[offset + 22] if new_group == prev_group else prev_row[offset + 16]),
            3: (prev_row[offset + 23] if new_group == prev_group else prev_row[offset + 17], prev_row[offset + 24] if new_group == prev_group else prev_row[offset + 18]),
        }
        
        lower_bands = {}
        upper_bands = {}
        supertrends = {}

        for n in range(1, 4):
            lower_band = (high + low) / 2 - (n * ATR)
            upper_band = (high + low) / 2 + (n * ATR)
            
            trend = (
                1 if close > prev_lower_upper[n][1] else
                -1 if close < prev_lower_upper[n][0] else
                trends[n]
            )
            
            if trend == 1 and lower_band < prev_lower_upper[n][0] and prev_row[0] == new_row[0]:
                lower_band = prev_lower_upper[n][0]
            if trend == -1 and upper_band > prev_lower_upper[n][1] and prev_row[0] == new_row[0]:
                upper_band = prev_lower_upper[n][1]
            
            lower_bands[n] = lower_band
            upper_bands[n] = upper_band
            supertrends[n] = lower_band if trend == 1 else upper_band
            
            trends[n] = trend

        new_row[offset + 9:offset + 31] = [
            round(value, 2) if isinstance(value, (int, float)) else value
            for value in [
                prev_close, sum_TR, ATR, TR,
                lower_bands[1], upper_bands[1], lower_bands[2], upper_bands[2],
                lower_bands[3], upper_bands[3],
                prev_lower_upper[1][0], prev_lower_upper[1][1],
                prev_lower_upper[2][0], prev_lower_upper[2][1],
                prev_lower_upper[3][0], prev_lower_upper[3][1],
                trends[1], trends[2], trends[3],
                supertrends[1], supertrends[2], supertrends[3]
            ]
        ]
        
        newtrend1, newtrend2, uptrend1 = prev_row[offset + 31], prev_row[offset + 32], prev_row[offset + 33]
        uptrend2, prev_sar1, prev_sar2 = prev_row[offset + 34], prev_row[offset + 35] if new_group == prev_group else prev_row[offset + 43], prev_row[offset + 36] if new_group == prev_group else prev_row[offset + 44]
        AF1, AF2, EP1, EP2 = prev_row[offset + 39], prev_row[offset + 40], prev_row[offset + 41], prev_row[offset + 42]
        sar1, sar2 = prev_row[offset + 43], prev_row[offset + 44]

        if current_date != prev_date:
            if high < prev_low:
                sar1 = prev_low - 0.75*(prev_low - high)
            elif low > prev_high:
                sar1 = prev_high + 0.75*(low-prev_high)
            else:
                sar1 = prev_sar1
            sar2 = sar1

        if uptrend1 == 1:
            if not session:
                sar1 = prev_sar1 + AF1 * (EP1 - prev_sar1)
                sar1 = min(sar1, low, prev_low)
            if high > EP1:
                EP1 = high
                AF1 = min(AF1 + af_increment1, af_maximum1)
            if close <= sar1:
                uptrend1 = False
                newtrend1 = True
                sar1 = EP1
                EP1 = min(low, prev_low)
                AF1 = af_initial1
        else:
            if not session:
                sar1 = prev_sar1 - AF1 * (prev_sar1 - EP1)
                sar1 = max(sar1, prev_high, high)
            if low < EP1:
                EP1 = low
                AF1 = min(AF1 + af_increment1, af_maximum1)
            if close >= sar1:
                uptrend1 = True
                newtrend1 = True
                sar1 = EP1
                EP1 = max(high, prev_high)
                AF1 = af_initial1
        if uptrend2 == 1:
            if not session:
                sar2 = prev_sar2 + AF2 * (EP2 - prev_sar2)
                sar2 = min(sar2, low, prev_low)
            if high > EP2:
                EP2 = high
                AF2 = min(AF2 + af_increment2, af_maximum2)
            if close <= sar2:
                uptrend2 = False
                newtrend2 = True
                sar2 = EP2
                EP2 = min(low, prev_low)
                AF2 = af_initial1
        else:
            if not session:
                sar2 = prev_sar2 - AF2 * (prev_sar2 - EP2)
                sar2 = max(sar2, prev_high, high)
            if low < EP2:
                EP2 = low
                AF2 = min(AF2 + af_increment2, af_maximum2)
            if close >= sar2:
                uptrend2 = True
                newtrend2 = True
                sar2 = EP2
                EP2 = max(high, prev_high)
                AF2 = af_initial2
                
        trendSAR1 = 1 if uptrend1 else -1
        trendSAR2 = 1 if uptrend2 else -1   
        
        new_row[offset + 31:offset + 47] = [
            round(value, 2) if isinstance(value, (int, float)) else value
            for value in [
                newtrend1, newtrend2, uptrend1, uptrend2, prev_sar1, prev_sar2, prev_low, prev_high,
                AF1, AF2, EP1, EP2, sar1, sar2, trendSAR1, trendSAR2
            ]
        ]
        
        prevhaOpen1 = prev_row[offset + 54] if new_group == prev_group else prev_row[offset + 48]
        prevhaClose1 = prev_row[offset + 52] if new_group == prev_group else prev_row[offset + 49]
        
        prev_prevhaOpen1 = prev_row[offset + 56] if new_group == prev_group else prev_row[offset + 54]
        prev_prevhaClose1 = prev_row[offset + 57] if new_group == prev_group else prev_row[offset + 52]
       
        maOpen1 = (open_price + prev_open)/2
        maHigh1 = (high + prev_high)/2
        maLow1 = (low + prev_low)/2
        maClose1 = (close + prev_close)/2

        haClose1 = (maOpen1 + maHigh1 + maLow1 + maClose1)/4
        haOpen1 = (prevhaClose1 + prevhaOpen1)/2
        haHigh1 = max(maHigh1, haOpen1, haClose1)
        haLow1 = min(maLow1, haOpen1, haClose1)

        signalOpen1 = (haOpen1 + prevhaOpen1)/2
        signalClose1 = (haClose1 + prevhaClose1)/2
        
        signalOpen3 = (haOpen1 + prevhaOpen1 + prev_prevhaOpen1)/3
        signalClose3 = (haClose1 + prevhaClose1 + prev_prevhaClose1)/3
        
        trendTD1 = 1 if signalClose1 > signalOpen1 else -1
        trendTD3 = 1 if signalClose3 > signalOpen3 else -1
        
        prev_sumOpen = prev_row[offset + 68] if new_group == prev_group else prev_row[offset + 60]
        prev_sumHigh = prev_row[offset + 69] if new_group == prev_group else prev_row[offset + 61]
        prev_sumLow = prev_row[offset + 70] if new_group == prev_group else prev_row[offset + 62]
        prev_sumClose = prev_row[offset + 71] if new_group == prev_group else prev_row[offset + 63]
        
        prev_vxmaOpen = prev_row[offset + 72] if new_group == prev_group else prev_row[offset + 64]
        prev_vxmaHigh = prev_row[offset + 73] if new_group == prev_group else prev_row[offset + 65]
        prev_vxmaLow = prev_row[offset + 74] if new_group == prev_group else prev_row[offset + 66]
        prev_vxmaClose = prev_row[offset + 75] if new_group == prev_group else prev_row[offset + 67]
        
        maOpen2 = (prev_sumOpen - prev_vxmaOpen + open_price)/2
        maHigh2 = (prev_sumHigh - prev_vxmaHigh + high)/2
        maLow2 = (prev_sumLow - prev_vxmaLow + low)/2
        maClose2 = (prev_sumClose - prev_vxmaClose + close)/2

        sumOpen = prev_sumOpen - prev_vxmaOpen + open_price
        sumHigh = prev_sumHigh - prev_vxmaHigh + high
        sumLow = prev_sumLow - prev_vxmaLow + low
        sumClose = prev_sumClose - prev_vxmaClose + close
        
        vxmaOpen = (sumOpen - prev_vxmaOpen + open_price)/2
        vxmaHigh = (sumHigh - prev_vxmaHigh + high)/2
        vxmaLow = (sumLow - prev_vxmaLow + low)/2
        vxmaClose = (sumClose - prev_vxmaClose + close)/2
        
        prevhaOpen2 = prev_row[offset + 55] if new_group == prev_group else prev_row[offset + 50]
        prevhaClose2 = prev_row[offset + 53] if new_group == prev_group else prev_row[offset + 51]
        
        prev_prevhaOpen2 = prev_row[offset + 58] if new_group == prev_group else prev_row[offset + 55]
        prev_prevhaClose2 = prev_row[offset + 59] if new_group == prev_group else prev_row[offset + 53]
      
        haClose2 = (maOpen2 + maHigh2 + maLow2 + maClose2)/4
        haOpen2 = (prevhaClose2 + prevhaOpen2)/2
        haHigh2 = max(maHigh2, haOpen2, haClose2)
        haLow2 = min(maLow2, haOpen2, haClose2)
        
        signalOpen2 = (haOpen2 + prevhaOpen2)/2
        signalClose2 = (haClose2 + prevhaClose2)/2

        signalOpen4 = (haOpen2 + prevhaOpen2 + prev_prevhaOpen2)/3
        signalClose4 = (haClose2 + prevhaClose2 + prev_prevhaClose2)/3
        
        trendTD2 = 1 if signalClose2 > signalOpen2 else -1
        trendTD4 = 1 if signalClose4 > signalOpen4 else -1
        
        new_row[offset + 47:offset + 89] = [
            round(value, 2) if isinstance(value, (int, float)) else value
            for value in [
                prev_open, haOpen1, haClose1, haOpen2, haClose2, prevhaClose1, prevhaClose2, prevhaOpen1, prevhaOpen2,
                prev_prevhaOpen1, prev_prevhaClose1, prev_prevhaOpen2, prev_prevhaClose2, sumOpen, sumHigh, sumLow,
                sumClose, vxmaOpen, vxmaHigh, vxmaLow, vxmaClose, prev_sumOpen, prev_sumHigh, prev_sumLow,
                prev_sumClose, prev_vxmaOpen, prev_vxmaHigh, prev_vxmaLow, prev_vxmaClose, signalOpen1, signalClose1,
                signalOpen2, signalClose2, signalOpen3, signalClose3, signalOpen4, signalClose4, trendTD1, trendTD2, 
                trendTD3, trendTD4, prev_date
            ]
        ]
            
    return new_row
"""

def calculate_adaptive_supertrend(df):
    df1 = df.copy()
    
    updevmax, downdevmax, upmax, downmax = 15, 20, 25, 35
    
    high, low, close, session = df1['High'].values, df1['Low'].values, df1['Close'].values, df1['Session'].values
    prev_close, body_range, high_prev_close = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    low_prev_close, multiplier = np.zeros(len(df1)), np.zeros(len(df1))
    true_range, atr, upperband = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    lowerband, supertrend, trendST, trend, prev_trend = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)), 1, 0
     
    uptrenddiff, uptrendavg, uptrendmeandiff = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    uptrendtimes, uptrendsumtotal, uptrendmin, uptrendmax = 0, 0, 1000000, 0
    uptrendmeansum, uptrenddoublemean, uptrendsumofsquares = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)) 
    uptrendmeantimes, uptrendmeansumtotal, uptrendsumofsquarestotal = 0, 0, 0
    uptrendstddev, longmultiplier, uptrendmaximum = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    uptrendnormalized = np.zeros(len(df1))
    
    downtrenddiff, downtrendavg = np.zeros(len(df1)), np.zeros(len(df1))
    downtrendtimes, downtrendsumtotal, downtrendmin, downtrendmax = 0, 0, 1000000, 0
    downtrendmeansum, downtrenddoublemean, downtrendsumofsquares = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1)) 
    downtrendmeantimes, downtrendmeansumtotal, downtrendsumofsquarestotal = 0, 0, 0
    downtrendstddev, shortmultiplier, downtrendmaximum = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    downtrendmeandiff, downtrendnormalized = np.zeros(len(df1)), np.zeros(len(df1))
    
    tradeST = np.full(len(df1), np.nan)

    for i in range(1, len(df1)):
        multiplier[i] = 3
        prev_close[i] = close[i-1]
        prev_upperband[i] = upperband[i-1]
        prev_lowerband[i] = lowerband[i-1]
        prev_low[i] = low[i-1]
        body_range[i] = high[i]-low[i]
        high_prev_close[i] = abs(high[i] - prev_close[i])
        low_prev_close[i] = abs(low[i] - prev_close[i])
        true_range[i] = max(body_range[i], high_prev_close[i], low_prev_close[i])
        atr[i] = np.nan if i == 1 else np.mean(true_range[1:i+1])
        
        if i==1:
            upperband[i] = (high[i] + low[i])/2 + (multiplier[i] * atr[i])
            lowerband[i] = (high[i] + low[i])/2 - (multiplier[i] * atr[i])

            if high[i] > prev_upperband[i]:
                trend = 1
            elif low[i] < prev_lowerband[i]:
                trend = -1
        
        if (trend == 1) and (prev_trend == 1):
            uptrenddiff[i] = low[i] - prev_low[i]
            uptrendtimes += 1
            uptrendsumtotal += uptrenddiff[i]
            uptrendavg[i] = uptrendsumtotal / uptrendtimes

            uptrendmeandiff[i] = max(0, uptrenddiff[i] - uptrendavg[i])

            if 0 < uptrendmeandiff[i] < uptrendmin:
                uptrendmin = uptrendmeandiff[i]
        
            if uptrendmeandiff[i] > 0:
                meanlength = 50 if (i>50) else i
                for j in range(meanlength):
                    if uptrendmeandiff[i-j] > 0:
                        uptrendmeansumtotal += uptrendmeandiff[i-j]
                        uptrendmeantimes += 1
                        uptrendmeansum[i] = uptrendmeansumtotal
                if uptrendmeantimes > 0:
                    uptrenddoublemean[i] = uptrendmeansum[i]/uptrendmeantimes

            if uptrendmeandiff[i] > 0:
                stddevlength = 50 if (i>50) else i
                for j in range(stddevlength):
                    if uptrendmeandiff[i-j] > 0:
                        diff_squared = (uptrendmeandiff[i-j] - uptrenddoublemean[i]) ** 2
                        uptrendsumofsquarestotal += diff_squared
                        uptrendsumofsquares[i] = uptrendsumofsquarestotal
                if uptrendmeantimes > 1:
                    uptrendstddev[i] = math.sqrt(uptrendsumofsquares[i]/(uptrendmeantimes-1))

            if uptrendmeandiff[i] >= (uptrenddoublemean[i] + 2*(uptrendstddev[i])):
                longmultiplier[i] = 1

##            if (uptrendmeandiff[i] > (uptrenddoublemean[i] + uptrendstddev[i])):
##                uptrendmeandiff[i] = uptrenddoublemean[i] + uptrendstddev[i]

##            if (uptrendmeandiff[i] > uptrendmax) and (((uptrenddoublemean[i] > 2*(uptrendstddev[i])) and (uptrendmax > upmax)) or (uptrendstddev[i] > updevmax)):
##                uptrendmeandiff[i] = uptrendmax

            uptrendmax = uptrendmeandiff[i] if (uptrendmeandiff[i] > uptrendmax) else uptrendmax
            uptrendmaximum[i] = uptrendmax

            if uptrendmax > 0 and uptrendmin >= 0 and uptrendmin < 1000000 and (uptrendmax - uptrendmin) != 0:
                uptrendnormalized[i] = (uptrendmeandiff[i] - uptrendmin)/(uptrendmax-uptrendmin)

            uptrendnormalized[i] = max(0, uptrendnormalized[i])
            uptrendnormalized[i] = (1-uptrendnormalized[i])*2
            
            if uptrendmeandiff[i] == uptrendmaximum[i]:
                uptrendnormalized[i] = 1
                
            multiplier[i] = uptrendnormalized[i]
            
        if (trend == -1) and (prev_trend == -1):
            downtrenddiff[i] = high[i-1] - high[i]
            downtrendtimes += 1
            downtrendsumtotal += downtrenddiff[i]
            downtrendavg[i] = downtrendsumtotal / downtrendtimes

            downtrendmeandiff[i] = max(0, downtrenddiff[i] - downtrendavg[i])

            if 0 < downtrendmeandiff[i] < downtrendmin:
                downtrendmin = uptrendmeandiff[i]
        
            if downtrendmeandiff[i] > 0:
                meanlength = 50 if (i>50) else i
                for j in range(meanlength):
                    if downtrendmeandiff[i-j] > 0:
                        downtrendmeansumtotal += uptrendmeandiff[i-j]
                        downtrendmeantimes += 1
                        downtrendmeansum[i] = uptrendmeansumtotal
                if downtrendmeantimes > 0:
                    downtrenddoublemean[i] = downtrendmeansum[i]/downtrendmeantimes

            if downtrendmeandiff[i] > 0:
                stddevlength = 50 if (i>50) else i
                for j in range(stddevlength):
                    if downtrendmeandiff[i-j] > 0:
                        diff_squared = (downtrendmeandiff[i-j] - downtrenddoublemean[i]) ** 2
                        downtrendsumofsquarestotal += diff_squared
                        downtrendsumofsquares[i] = downtrendsumofsquarestotal
                if downtrendmeantimes > 1:
                    downtrendstddev[i] = math.sqrt(downtrendsumofsquares[i]/(downtrendmeantimes-1))

            if downtrendmeandiff[i] >= (downtrenddoublemean[i] + 2*(downtrendstddev[i])):
                shortmultiplier[i] = 1

##            if (downtrendmeandiff[i] > (downtrenddoublemean[i] + downtrendstddev[i])):
##                downtrendmeandiff[i] = downtrenddoublemean[i] + downtrendstddev[i]

 ##           if (downtrendmeandiff[i] > downtrendmax) and (((downtrenddoublemean[i] > 2*(downtrendstddev[i])) and (downtrendmax > downmax)) or (downtrendstddev[i] > downdevmax)):
##                downtrendmeandiff[i] = downtrendmax

            downtrendmax = downtrendmeandiff[i] if (downtrendmeandiff[i] > downtrendmax) else downtrendmax
            downtrendmaximum[i] = downtrendmax

            if downtrendmax > 0 and downtrendmin >= 0 and downtrendmin < 1000000 and (downtrendmax - downtrendmin) != 0:
                downtrendnormalized[i] = (downtrendmeandiff[i] - downtrendmin)/(downtrendmaximum[i]-downtrendmin)
            downtrendnormalized[i] = max(0, downtrendnormalized[i])
            downtrendnormalized[i] = (1-downtrendnormalized[i])*2
            if downtrendmeandiff[i] == downtrendmaximum[i]:
                downtrendnormalized[i] = 1
                
            multiplier[i] = downtrendnormalized[i]
            
        if session[i] == 0:
            multiplier[i] = 1
        
        prev_trend = trend
        
        upperband[i] = (high[i] + low[i])/2 + (multiplier[i] * atr[i])
        lowerband[i] = (high[i] + low[i])/2 - (multiplier[i] * atr[i])

        if high[i] > upperband[i-1]:
            trend = 1
            if trendST[i-1] != 1:
                tradeST[i] = upperband[i-1]
            else:
                if (lowerband[i] < lowerband[i-1]):
                    lowerband[i] = lowerband[i-1] 
        elif low[i] < lowerband[i-1]:
            trend = -1
            if trendST[i-1] != -1:
                tradeST[i] = -1*lowerband[i-1]
            else:
                if (upperband[i] > upperband[i-1]):
                    upperband[i] = upperband[i-1]
        else:
            if trend == 1 and prev_trend == 1 and (lowerband[i] < lowerband[i-1]):
                lowerband[i] = lowerband[i-1]
            elif trend == -1 and prev_trend == -1 and (upperband[i] > upperband[i-1]):
                upperband[i] = upperband[i-1]
                
        if trend == 1:
            supertrend[i] = lowerband[i]
        else:
            supertrend[i] = upperband[i]
            
        trendST[i] = trend
    
#    df1['uptrenddiff'] = uptrenddiff
#    df1['downtrenddiff'] = downtrenddiff
    df1['multiplier'] = multiplier
    df1['ATR'] = atr
#    df1['UpperBand'] = upperband
#    df1['LowerBand'] = lowerband
    df1['Supertrend'] = supertrend
    df1['TrendAST'] = trendST
    df1['TradeAST'] = tradeST
    
    return df1

def calculate_AdaptiveSAR(df):
    updevmax = 15
    downdevmax = 20
    upmax = 25
    downmax = 35

    df1 = df.copy()
    high = df1['High'].values
    low = df1['Low'].values
    session = df1['Session'].values
    sar = np.zeros(len(df1))
    TrendSAR = np.zeros(len(df1))

    uptrend = False
    prev_uptrend = False
    newtrend = False
    EP = np.zeros(len(df1))
    AF = np.zeros(len(df1))

    uptrendsum, uptrenddiff, uptrendavg = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    uptrendmeandiff, uptrendmeandiffcopy, uptrendnormalized = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    uptrendtimes, uptrendsumtotal, uptrendstddev = 0, 0, np.zeros(len(df1))
    uptrendsumofsquarestotal, uptrendmeansumtotal = 0, 0
    uptrendmeansum, uptrenddoublemean, uptrendsumofsquares = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    uptrendmin, uptrendmax, longmultiplier = 1000000, 0, np.zeros(len(df1))
    downtrendsum, downtrenddiff, downtrendavg = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    downtrendmeandiff, downtrendmeandiffcopy, downtrendnormalized = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    downtrendtimes, downtrendsumtotal, downtrendstddev = 0, 0, np.zeros(len(df1))
    downtrendsumofsquarestotal, downtrendmeansumtotal = 0, 0
    downtrendmeansum, downtrenddoublemean, downtrendsumofsquares = np.zeros(len(df1)), np.zeros(len(df1)), np.zeros(len(df1))
    downtrendmin, downtrendmax, shortmultiplier = 1000000, 0, np.zeros(len(df1))
    uptrendmaximum, downtrendmaximum = np.zeros(len(df1)), np.zeros(len(df1))
    lastuptrend, lastdowntrend = 0, 0
    EPLong, EPShort = np.zeros(len(df1)), np.zeros(len(df1))
    times, times1 = 0, 0

    for i in range(1, len(df1)):
        uptrendmeantimes, uptrendmeansumtotal, uptrendsumofsquarestotal = 0, 0, 0
        downtrendmeantimes, downtrendmeansumtotal, downtrendsumofsquarestotal = 0, 0, 0
        times, times1 = 0, 0
        newtrend = False
        if i == 1:
            if high[i] > high[i-1]:
                uptrend = True
                EP[i] = high[i]
                sar[i] = low[i-1]
            else:
                uptrend = False
                EP[i] = low[i]
                sar[i] = high[i-1]
        else:
            if uptrend and prev_uptrend and (session[i] != 0):
                uptrendsum[i] = uptrendsumtotal + (low[i]-low[i-1])
                uptrendtimes = uptrendtimes + 1
                uptrenddiff[i] = uptrendsum[i] - uptrendsumtotal
                uptrendsumtotal = uptrendsumtotal + uptrenddiff[i]
                uptrendavg[i] = uptrendsum[i]/uptrendtimes
                if uptrenddiff[i] > 0:
                    uptrendmeandiff[i] = uptrenddiff[i] - uptrendavg[i]
                else:
                    uptrendmeandiff[i] = 0
                if uptrendmeandiff[i] <= 0:
                    uptrendmeandiff[i] = 0
                if (uptrendmeandiff[i] > 0) and (uptrendmeandiff[i] < uptrendmin):
                    uptrendmin = uptrendmeandiff[i]

            if uptrendmeandiff[i] > 0:
                if i < 50:
                    for j in range(i):
                        if uptrendmeandiff[i-j] > 0:
                            uptrendmeansum[i] = uptrendmeansumtotal + uptrendmeandiff[i-j]
                            uptrendmeantimes = uptrendmeantimes + 1
                            uptrendmeansumtotal = uptrendmeansumtotal + uptrendmeandiff[i-j]
                    if uptrendmeantimes > 0:
                        uptrenddoublemean[i] = uptrendmeansum[i]/uptrendmeantimes
                else:
                    for j in range(50):
                        if uptrendmeandiff[i-j] > 0:
                            uptrendmeansum[i] = uptrendmeansumtotal + uptrendmeandiff[i-j]
                            uptrendmeantimes = uptrendmeantimes + 1
                            uptrendmeansumtotal = uptrendmeansumtotal + uptrendmeandiff[i-j]
                    if uptrendmeantimes > 0:
                        uptrenddoublemean[i] = uptrendmeansum[i]/uptrendmeantimes

            if uptrendmeandiff[i] > 0:
                if i < 50:
                    for k in range(i):
                        if uptrendmeandiff[i-k] > 0:
                            uptrendsumofsquares[i] = uptrendsumofsquarestotal + (uptrendmeandiff[i-k] - uptrenddoublemean[i])**2
                            uptrendsumofsquarestotal = uptrendsumofsquarestotal + (uptrendmeandiff[i-k] - uptrenddoublemean[i])**2
                    if uptrendmeantimes > 1:
                        uptrendstddev[i] = math.sqrt(uptrendsumofsquares[i]/(uptrendmeantimes-1))
                else:
                    for k in range(50):
                        if uptrendmeandiff[i-k] > 0:
                            uptrendsumofsquares[i] = uptrendsumofsquarestotal + (uptrendmeandiff[i-k] - uptrenddoublemean[i])**2
                            uptrendsumofsquarestotal = uptrendsumofsquarestotal + (uptrendmeandiff[i-k] - uptrenddoublemean[i])**2
                    if uptrendmeantimes > 1:
                        uptrendstddev[i] = math.sqrt(uptrendsumofsquares[i]/(uptrendmeantimes-1))

            if uptrendmeandiff[i] >= (uptrenddoublemean[i] + 2*(uptrendstddev[i])):
                longmultiplier[i] = 1

            if (uptrendmeandiff[i] > (uptrenddoublemean[i] + uptrendstddev[i])):
                uptrendmeandiff[i] = uptrenddoublemean[i] + uptrendstddev[i]

            if (uptrendmeandiff[i] > uptrendmax) and (((uptrenddoublemean[i] > 2*(uptrendstddev[i])) and (uptrendmax > upmax)) or (uptrendstddev[i] > updevmax)):
                uptrendmeandiff[i] = uptrendmax

            if (uptrend & prev_uptrend) and (uptrendmeandiff[i] > uptrendmax):
                uptrendmax = uptrendmeandiff[i]

            uptrendmaximum[i] = uptrendmax

            if (uptrend & prev_uptrend):
                if uptrendmax > 0 and uptrendmin > 0 and uptrendmin < 1000000 and (uptrendmax - uptrendmin) != 0:
                    uptrendnormalized[i] = (uptrendmeandiff[i] - uptrendmin)/(uptrendmax-uptrendmin)
                if uptrendnormalized[i] <= 0.02:
                    uptrendnormalized[i] = 0.02

            if (uptrend == False) and (prev_uptrend == False):
                downtrendsum[i] = downtrendsumtotal + (high[i-1]-high[i])
                downtrendtimes = downtrendtimes + 1
                downtrenddiff[i] = downtrendsum[i] - downtrendsumtotal
                downtrendsumtotal = downtrendsumtotal + downtrenddiff[i]
                downtrendavg[i] = downtrendsum[i]/downtrendtimes
                if downtrenddiff[i] > 0:
                    downtrendmeandiff[i] = downtrenddiff[i] - downtrendavg[i]
                else:
                    downtrendmeandiff[i] = 0
                if downtrendmeandiff[i] <= 0:
                    downtrendmeandiff[i] = 0
                if (downtrendmeandiff[i] > 0) and (downtrendmeandiff[i] < downtrendmin):
                    downtrendmin = downtrendmeandiff[i]
                downtrendmeandiffcopy = np.copy(downtrendmeandiff)

            if downtrendmeandiff[i] > 0:
                if i < 50:
                    for m in range(i):
                        if downtrendmeandiff[i-m] > 0:
                            downtrendmeansum[i] = downtrendmeansumtotal + downtrendmeandiff[i-m]
                            downtrendmeantimes = downtrendmeantimes + 1
                            downtrendmeansumtotal = downtrendmeansumtotal + downtrendmeandiff[i-m]
                    if downtrendmeantimes > 0:
                        downtrenddoublemean[i] = downtrendmeansum[i]/downtrendmeantimes
                else:
                    for m in range(50):
                        if downtrendmeandiff[i-m] > 0:
                            downtrendmeansum[i] = downtrendmeansumtotal + downtrendmeandiff[i-m]
                            downtrendmeantimes = downtrendmeantimes + 1
                            downtrendmeansumtotal = downtrendmeansumtotal + downtrendmeandiff[i-m]
                    if downtrendmeantimes > 0:
                        downtrenddoublemean[i] = downtrendmeansum[i]/downtrendmeantimes

            if downtrendmeandiff[i] > 0:
                if i < 50:
                    for n in range(i):
                        if downtrendmeandiff[i-n] > 0:
                            downtrendsumofsquares[i] = downtrendsumofsquarestotal + (downtrendmeandiff[i-n] - downtrenddoublemean[i])**2
                            downtrendsumofsquarestotal = downtrendsumofsquarestotal + (downtrendmeandiff[i-n] - downtrenddoublemean[i])**2
                    if downtrendmeantimes > 1:
                        downtrendstddev[i] = math.sqrt(downtrendsumofsquares[i]/(downtrendmeantimes-1))
                else:
                    for n in range(50):
                        if downtrendmeandiff[i-n] > 0:
                            downtrendsumofsquares[i] = downtrendsumofsquarestotal + (downtrendmeandiff[i-n] - downtrenddoublemean[i])**2
                            downtrendsumofsquarestotal = downtrendsumofsquarestotal + (downtrendmeandiff[i-n] - downtrenddoublemean[i])**2
                    if downtrendmeantimes > 1:
                        downtrendstddev[i] = math.sqrt(downtrendsumofsquares[i]/(downtrendmeantimes-1))

            if downtrendmeandiff[i] >= (downtrenddoublemean[i] + 2*(downtrendstddev[i])):
                shortmultiplier[i] = 1

            if (downtrendmeandiff[i] > (downtrenddoublemean[i] + downtrendstddev[i])):
                downtrendmeandiff[i] = downtrenddoublemean[i] + downtrendstddev[i]

            if (downtrendmeandiff[i] > downtrendmax) and (((downtrenddoublemean[i] > 2*(downtrendstddev[i])) and (downtrendmax > downmax)) or (downtrendstddev[i] > downdevmax)):
                downtrendmeandiff[i] = downtrendmax

            if (uptrend == False) and (prev_uptrend == False) and (downtrendmeandiff[i] > downtrendmax):
                downtrendmax = downtrendmeandiff[i]

            downtrendmaximum[i] = downtrendmax

            if (uptrend == False) and (prev_uptrend == False):
                if downtrendmax > 0 and downtrendmin > 0 and downtrendmin < 1000000 and (downtrendmax - downtrendmin) != 0:
                    downtrendnormalized[i] = (downtrendmeandiff[i] - downtrendmin)/(downtrendmax-downtrendmin)
                if downtrendnormalized[i] <= 0.02:
                    downtrendnormalized[i] = 0.02

            if uptrend:
                EP[i] = max(high[i], EP[i-1])
            else:
                EP[i] = min(low[i], EP[i-1])

            if uptrend and prev_uptrend:
                AF[i] = uptrendnormalized[i]

            if (uptrend == False) and (prev_uptrend == False):
                AF[i] = downtrendnormalized[i]

            sar[i] = sar[i-1] + (AF[i]*(EP[i] - sar[i-1]))

            if uptrend:
                if longmultiplier[i] == 0:
                    sar[i] = min(sar[i], low[i-1])
                else:
                    if AF[i] == 1:
                        sar[i] = min(sar[i], low[i-1] + 0.75*(low[i] - low[i-1]))
                    else:
                        sar[i] = min(sar[i], (low[i] + low[i-1])/2)
                if low[i] <= sar[i]:
                    prev_uptrend = False
                    uptrend = False
                    newtrend = True
                    for a in range(1, (i-lastuptrend)+1):
                        if (high[i-a] > high[i]):
                            EPLong[i] = EPLong[i] + high[i-a]
                            times = times+1
                    if EPLong[i] != 0:
                        if times != 0:
                            EPLong[i] = EPLong[i]/times
                        sar[i] = max(high[i], EPLong[i])
                    else:
                        sar[i] = max(EP[i-1], high[i])
                    EP[i] = min(low[i], low[i-1])
                    lastdowntrend = i
                else:
                    prev_uptrend = True
                    uptrend = True
                    newtrend = False
            else:
                if shortmultiplier[i] == 0:
                    sar[i] = max(sar[i], high[i-1])
                else:
                    if AF[i] == 1:
                        sar[i] = max(sar[i], high[i-1] - 0.75*(high[i-1] - high[i]))
                    else:
                        sar[i] = max(sar[i], (high[i] + high[i-1])/2)
                if high[i] >= sar[i]:
                    prev_uptrend = True
                    uptrend = True
                    newtrend = True
                    for b in range(1, (i-lastdowntrend)+1):
                        if (low[i-b] < low[i]):
                            EPShort[i] = EPShort[i] + low[i-b]
                            times1 = times1 + 1
                    if EPShort[i] != 0:
                        if times1 != 0:
                            EPShort[i] = EPShort[i]/times1
                        sar[i] = min(low[i], EPShort[i])
                    else:
                        sar[i] = min(low[i], EP[i-1])
                    EP[i] = max(high[i], high[i-1])
                    lastuptrend = i
                else:
                    prev_uptrend = False
                    uptrend = False
                    newtrend = False

            if session[i] == 0:
                if high[i] < low[i-1]:
                    sar[i] = low[i-1] - 0.75*(low[i-1] - high[i])
                if low[i] > high[i-1]:
                    sar[i] = high[i-1] + 0.75*(low[i] - high[i-1])

        TrendSAR[i] = -1 if low[i] < sar[i] else 1

    df1['SAR'] = sar
    df1['SAR'] = df1['SAR'].round(2)
    df1['TrendASAR'] = TrendSAR
    df1['TradeASAR'] = np.where((df1['TrendASAR'] > 0) & (df1['TrendASAR'].shift(1) < 0) & (df1['Session'] != 0), df1['SAR'].shift(1), np.nan)
    df1['TradeASAR'] = np.where((df1['TrendASAR'] < 0) & (df1['TrendASAR'].shift(1) > 0) & (df1['Session'] != 0), df1['SAR'].shift(1)*-1, df1['TradeASAR'])

    return df1