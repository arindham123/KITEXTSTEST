import pandas as pd
import numpy as np
import math
import time
from numba import njit, float64, int64

@njit
def calculate_live_supertrend_numba(new_row, prev_row, period, multipliers, element, len_intervals, groups):
    for i in range(len_intervals):
        offset = i * element
        group = groups[i]

        session = new_row[offset+9]

        if np.isnan(prev_row[offset+1]):
            prev_open, prev_high, prev_low, prev_close = np.nan, np.nan, np.nan, np.nan
            open_price, high, low, close = new_row[offset+1], new_row[offset+2], new_row[offset+3], new_row[offset+4]
            TR, sum_TR, ATR = 0, 0, 0

            trends = np.zeros(3)
            prev_lower_upper = np.zeros((3, 2))
        else:
            prev_open = prev_row[offset+10] if group == 1 else prev_row[offset+1]
            prev_close = prev_row[offset+13] if group == 1 else prev_row[offset+4]
            prev_low = prev_row[offset+12] if group == 1 else prev_row[offset+3]
            prev_high = prev_row[offset+11] if group == 1 else prev_row[offset+2]

            open_price, high, low, close = new_row[offset+1], new_row[offset+2], new_row[offset+3], new_row[offset+4]

            if not np.isnan(prev_close):
                TR = max(high - low, abs(high - prev_close), abs(low - prev_close))
            else:
                TR = high - low

            sum_TR = (prev_row[offset+14] + TR if group == 1 else (
                prev_row[offset+14] - prev_row[offset+16] + TR
            )) if session == 0 else TR

            ATR = sum_TR / min(period, max(new_row[offset+6], 1))
            
            trends = np.zeros(3)
            if session == 1:
                trends[0] = prev_row[offset + 29]
                trends[1] = prev_row[offset + 30]
                trends[2] = prev_row[offset + 31]
            else:
                trend_val = 1 if close >= prev_row[offset + 4] else -1
                trends[:] = trend_val

            prev_lower_upper = np.zeros((3, 2))
            for n in range(3):
                if group == 1:
                    prev_lower_upper[n, 0] = prev_row[offset + 23 + 2 * n]
                    prev_lower_upper[n, 1] = prev_row[offset + 24 + 2 * n]
                else:
                    prev_lower_upper[n, 0] = prev_row[offset + 17 + 2 * n]
                    prev_lower_upper[n, 1] = prev_row[offset + 18 + 2 * n]
            
        lower_bands = np.zeros(3)
        upper_bands = np.zeros(3)
        supertrends = np.zeros(3)

        for n in range(3):
            multiplier = multipliers[n]
            middle = (high + low) / 2
            lower_band = middle - multiplier * ATR
            upper_band = middle + multiplier * ATR

            trend = 0
            if close > prev_lower_upper[n, 1]:
                trend = 1
            elif close < prev_lower_upper[n, 0]:
                trend = -1
            else:
                trend = trends[n]

            if trend == 1 and lower_band < prev_lower_upper[n, 0] and prev_row[0] == new_row[0]:
                lower_band = prev_lower_upper[n, 0]
            if trend == -1 and upper_band > prev_lower_upper[n, 1] and prev_row[0] == new_row[0]:
                upper_band = prev_lower_upper[n, 1]

            lower_bands[n] = lower_band
            upper_bands[n] = upper_band
            supertrends[n] = lower_band if trend == 1 else upper_band

            trends[n] = trend

        assign_vals = np.zeros(25)
        assign_vals[0] = prev_open
        assign_vals[1] = prev_high
        assign_vals[2] = prev_low
        assign_vals[3] = prev_close
        assign_vals[4] = sum_TR
        assign_vals[5] = ATR
        assign_vals[6] = TR
        assign_vals[7:13] = np.concatenate((lower_bands, upper_bands))
        assign_vals[13:19] = prev_lower_upper.flatten()
        assign_vals[19:22] = trends
        assign_vals[22:25] = supertrends

        assign_vals = np.round(assign_vals, 2)

        for j in range(25):
            new_row[offset + 10 + j] = assign_vals[j]

    return new_row

@njit
def calculate_live_SAR_numba(new_row, prev_row, af_initials, af_increments, af_maximums, element, len_intervals, groups):
    for i in range(len_intervals):
        offset = i * element
        group = groups[i]

        session = new_row[offset+9]

        if session != 0:
            high, low, close = new_row[offset + 2], new_row[offset + 3], new_row[offset + 4]
            prev_high = prev_row[offset + 11] if group == 1 else prev_row[offset + 2]
            prev_low = prev_row[offset + 12] if group == 1 else prev_row[offset + 3]

            newtrend = np.zeros(3)
            uptrend = np.zeros(3)
            prev_sar = np.zeros(3)
            AF = np.zeros(3)
            EP = np.zeros(3)
            sar = np.zeros(3)
            trendSAR = np.zeros(3)
            prev_AF_change = np.zeros(3)

            for n in range(3):
                idx = offset + 34 + (n + 1)

                if np.isnan(prev_row[offset + 57]):
                    if not np.isnan(prev_high):
                        if high < prev_low:
                            sar[n] = prev_low - 0.75 * (prev_low - high)
                            uptrend[n] = 0
                            EP[n] = low
                        elif low > prev_high:
                            sar[n] = prev_high + 0.75 * (low - prev_high)
                            uptrend[n] = 1
                            EP[n] = high
                        else:
                            sar[n] = low
                            uptrend[n] = 1
                            EP[n] = high
                        newtrend[n] = 1
                        AF[n] = af_initials[n]
                    else:
                        sar[n] = low 
                        uptrend[n] = 1
                        EP[n] = high
                        newtrend[n] = 1
                        AF[n] = af_initials[n]
                    prev_AF_change[n] = 0.0
                else:
                    if np.isnan(prev_row[offset + 57 + (n + 1)]):
                        new_row[offset + 57 + (n + 1)] = 0.0

                    newtrend[n] = prev_row[offset + 34 + (n + 1)] if group == 1 else 0.0
                    uptrend[n] = prev_row[offset + 37 + (n + 1)]

                    EP[n] = prev_row[offset + 48 + (n + 1)]
                    sar[n] = prev_row[offset + 51 + (n + 1)]
                    prev_sar[n] = prev_row[offset + 51 + (n + 1)] if group == 0 else prev_row[offset + 40 + (n + 1)]

                    if session == 1.0:
                        prev_sar[n] = prev_row[offset + 51 + (n + 1)]
                    
                    AF[n] = prev_row[offset + 45 + (n + 1)]
                    prev_AF_change[n] = prev_row[offset + 57 + (n + 1)]

                    if group == 0:
                        prev_AF_change[n] = 0.0

                    if session == 1:
                        if high < prev_low:
                            sar[n] = prev_low - 0.75 * (prev_low - high)
                        elif low >= prev_high:
                            sar[n] = prev_high + 0.75 * (low - prev_high)
                        else:
                            sar[n] = prev_sar[n]

                    if uptrend[n] == 1.0:
                        if session != 1 and newtrend[n] == 0: 
                            sar[n] = prev_sar[n] + AF[n] * (EP[n] - prev_sar[n])
                            sar[n] = min(sar[n], low, prev_low)

                        if high > EP[n]:
                            EP[n] = high
                            if prev_AF_change[n] == 0.0:
                                AF[n] = min(AF[n] + af_increments[n], af_maximums[n])
                                prev_AF_change[n] = 1.0

                        if close < prev_row[offset + 51 + (n + 1)]:
                            uptrend[n] = 0.0
                            newtrend[n] = 1.0
                            sar[n] = max(high, EP[n])
                            EP[n] = min(low, prev_low)
                            AF[n] = af_initials[n]
                            prev_AF_change[n] = 1.0
                    else:
                        if session != 1 and newtrend[n] == 0:
                            sar[n] = prev_sar[n] + AF[n] * (EP[n] - prev_sar[n])
                            sar[n] = max(sar[n], high, prev_high)

                        if low < EP[n]:
                            EP[n] = low
                            if prev_AF_change[n] == 0.0:
                                AF[n] = min(AF[n] + af_increments[n], af_maximums[n])
                                prev_AF_change[n] = 1.0

                        if close > prev_row[offset + 51 + (n + 1)]:
                            uptrend[n] = 1.0
                            newtrend[n] = 1.0
                            sar[n] = min(low, EP[n])
                            EP[n] = max(high, prev_high)
                            AF[n] = af_initials[n]
                            prev_AF_change[n] = 1.0     

            for n in range(3):
                trendSAR[n] = 1.0 if uptrend[n] == 1.0 else -1.0

            assign_vals = np.array([
                newtrend[0], newtrend[1], newtrend[2],
                uptrend[0], uptrend[1], uptrend[2],
                prev_sar[0], prev_sar[1], prev_sar[2],
                prev_low, prev_high,
                AF[0], AF[1], AF[2],
                EP[0], EP[1], EP[2],
                sar[0], sar[1], sar[2],
                trendSAR[0], trendSAR[1], trendSAR[2],
                prev_AF_change[0], prev_AF_change[1], prev_AF_change[2]
            ])

            assign_vals = np.round(assign_vals, 2)
            new_row[offset + 35:offset + 61] = assign_vals

    return new_row

@njit
def calculate_live_trend_director_numba(new_row, prev_row, element, len_intervals, groups):
    def safe_get(value):
        if np.isnan(value):
            return 0.0
        return value

    def get_trend(signal_close, signal_open, prev_val, td_change, td_close, close, high, low):
        if signal_close > signal_open:
            if prev_val == -1:
                if td_change == 1:
                    if close > high:
                        return 1
                    else:
                        return prev_val
                else:
                    return 1
            else:
                return 1
        else:
            if prev_val == 1:
                if td_change == 1:
                    if close < low:
                        return -1
                    else:
                        return prev_val
                else:
                    return -1
            else:
                return -1
    
    for i in range(len_intervals):
        offset = i * element
        group = groups[i]

        session = new_row[offset+9]

        open_price, high, low, close = new_row[offset+1], new_row[offset+2], new_row[offset+3], new_row[offset+4]

        TD1Change, TD2Change, TD3Change, TD4Change = safe_get(prev_row[offset+134] if group == 1 else 0), safe_get(prev_row[offset+135] if group == 1 else 0), safe_get(prev_row[offset+136] if group == 1 else 0), safe_get(prev_row[offset+137] if group == 1 else 0)
        TDClose1, TDClose2, TDClose3, TDClose4 = safe_get(prev_row[offset+138] if group == 1 else 0), safe_get(prev_row[offset+139] if group == 1 else 0), safe_get(prev_row[offset+140] if group == 1 else 0), safe_get(prev_row[offset+141] if group == 1 else 0)

        prev_open = safe_get(prev_row[offset+11] if group == 1 else prev_row[offset+1])
        prev_high = safe_get(prev_row[offset+12] if group == 1 else prev_row[offset+2])
        prev_low = safe_get(prev_row[offset+13] if group == 1 else prev_row[offset+3])
        prev_close = safe_get(prev_row[offset+14] if group == 1 else prev_row[offset+4])

        prevhaOpen = safe_get(prev_row[offset + 64] if group == 1 else prev_row[offset + 61])
        prevhaClose = safe_get(prev_row[offset + 65] if group == 1 else prev_row[offset + 62])
        prevhaLow = safe_get(prev_row[offset + 66] if group == 1 else prev_row[offset + 63])

        prev_prevhaOpen = safe_get(prev_row[offset + 67] if group == 1 else prev_row[offset + 64])
        prev_prevhaClose = safe_get(prev_row[offset + 68] if group == 1 else prev_row[offset + 65])
        prev_prevhaLow = safe_get(prev_row[offset + 69] if group == 1 else prev_row[offset + 66])

        prev_sumOpen  = safe_get(prev_row[offset + 78]) if group == 1 else safe_get(prev_row[offset + 70])
        prev_sumHigh  = safe_get(prev_row[offset + 79]) if group == 1 else safe_get(prev_row[offset + 71])
        prev_sumLow   = safe_get(prev_row[offset + 80]) if group == 1 else safe_get(prev_row[offset + 72])
        prev_sumClose = safe_get(prev_row[offset + 81]) if group == 1 else safe_get(prev_row[offset + 73])

        prev_vxmaOpen  = safe_get(prev_row[offset + 82]) if group == 1 else safe_get(prev_row[offset + 74])
        prev_vxmaHigh  = safe_get(prev_row[offset + 83]) if group == 1 else safe_get(prev_row[offset + 75])
        prev_vxmaLow   = safe_get(prev_row[offset + 84]) if group == 1 else safe_get(prev_row[offset + 76])
        prev_vxmaClose = safe_get(prev_row[offset + 85]) if group == 1 else safe_get(prev_row[offset + 77])

        if session == 1:
            if high < prev_low:
                prev_value = prev_low - 0.75 * (prev_low - high)
            elif low > prev_high:
                prev_value = prev_high + 0.75 * (low - prev_high)
            else:
                prev_value = prev_open

            prevhaOpen, prevhaClose, prevhaLow = prev_value, prev_value, prev_value
            prev_prevhaOpen, prev_prevhaClose, prev_prevhaLow = prev_value, prev_value, prev_value
            prev_sumOpen, prev_sumHigh, prev_sumLow, prev_sumClose = prev_value*2, prev_value*2, prev_value*2, prev_value*2
            prev_vxmaOpen, prev_vxmaHigh, prev_vxmaLow, prev_vxmaClose = prev_value, prev_value, prev_value, prev_value
        
        maOpen = (prev_sumOpen - prev_vxmaOpen + open_price)/2
        maHigh = (prev_sumHigh - prev_vxmaHigh + high)/2
        maLow = (prev_sumLow - prev_vxmaLow + low)/2
        maClose = (prev_sumClose - prev_vxmaClose + close)/2

        sumOpen = prev_sumOpen - prev_vxmaOpen + open_price
        sumHigh = prev_sumHigh - prev_vxmaHigh + high
        sumLow = prev_sumLow - prev_vxmaLow + low
        sumClose = prev_sumClose - prev_vxmaClose + close
        
        vxmaOpen = (sumOpen - prev_vxmaOpen + open_price)/2
        vxmaHigh = (sumHigh - prev_vxmaHigh + high)/2
        vxmaLow = (sumLow - prev_vxmaLow + low)/2
        vxmaClose = (sumClose - prev_vxmaClose + close)/2

        haClose = (maOpen + maHigh + maLow + maClose)/4
        haOpen = (prevhaClose + prevhaOpen)/2
        haHigh = max(maHigh, haOpen, haClose)
        haLow = min(maLow, haOpen, haClose)

        prev_sumhaOpen1 = safe_get(prev_row[offset + 94] if group == 1 else prev_row[offset + 86])
        prev_sumhaHigh1 = safe_get(prev_row[offset + 95] if group == 1 else prev_row[offset + 87])
        prev_sumhaLow1 = safe_get(prev_row[offset + 96] if group == 1 else prev_row[offset + 88])
        prev_sumhaClose1 = safe_get(prev_row[offset + 97] if group == 1 else prev_row[offset + 89])
        
        prev_vxmahaOpen1 = safe_get(prev_row[offset + 98] if group == 1 else prev_row[offset + 90])
        prev_vxmahaHigh1 = safe_get(prev_row[offset + 99] if group == 1 else prev_row[offset + 91])
        prev_vxmahaLow1 = safe_get(prev_row[offset + 100] if group == 1 else prev_row[offset + 92])
        prev_vxmahaClose1 = safe_get(prev_row[offset + 101] if group == 1 else prev_row[offset + 93])

        if session == 1:
            if high < prev_low:
                prev_value = prev_low - 0.75 * (prev_low - high)
            elif low > prev_high:
                prev_value = prev_high + 0.75 * (low - prev_high)
            else:
                prev_value = prev_open

            prev_sumhaOpen1, prev_sumhaHigh1, prev_sumhaLow1, prev_sumhaClose1 = prev_value*2, prev_value*2, prev_value*2, prev_value*2
            prev_vxmahaOpen1, prev_vxmahaHigh1, prev_vxmahaLow1, prev_vxmahaClose1 = prev_value, prev_value, prev_value, prev_value

        signalOpen3 = (prev_sumhaOpen1 - prev_vxmahaOpen1 + haOpen)/2
        signalLow3 = (prev_sumhaLow1 - prev_vxmahaLow1 + haLow)/2
        signalClose3 = (prev_sumhaClose1 - prev_vxmahaClose1 + haClose)/2

        sumhaOpen1 = prev_sumhaOpen1 - prev_vxmahaOpen1 + haOpen
        sumhaHigh1 = prev_sumhaHigh1 - prev_vxmahaHigh1 + haHigh
        sumhaLow1 = prev_sumhaLow1 - prev_vxmahaLow1 + haLow
        sumhaClose1 = prev_sumhaClose1 - prev_vxmahaClose1 + haClose
        
        vxmahaOpen1 = (sumhaOpen1 - prev_vxmahaOpen1 + haOpen)/2
        vxmahaHigh1 = (sumhaHigh1 - prev_vxmahaHigh1 + haHigh)/2
        vxmahaLow1 = (sumhaLow1 - prev_vxmahaLow1 + haLow)/2
        vxmahaClose1 = (sumhaClose1 - prev_vxmahaClose1 + haClose)/2

        prev_sumhaOpen2 = safe_get(prev_row[offset + 110] if group == 1 else prev_row[offset + 102])
        prev_sumhaHigh2 = safe_get(prev_row[offset + 111] if group == 1 else prev_row[offset + 103])
        prev_sumhaLow2 = safe_get(prev_row[offset + 112] if group == 1 else prev_row[offset + 104])
        prev_sumhaClose2 = safe_get(prev_row[offset + 113] if group == 1 else prev_row[offset + 105])
        
        prev_vxmahaOpen2 = safe_get(prev_row[offset + 114] if group == 1 else prev_row[offset + 106])
        prev_vxmahaHigh2 = safe_get(prev_row[offset + 115] if group == 1 else prev_row[offset + 107])
        prev_vxmahaLow2 = safe_get(prev_row[offset + 116] if group == 1 else prev_row[offset + 108])
        prev_vxmahaClose2 = safe_get(prev_row[offset + 117] if group == 1 else prev_row[offset + 109])

        if session == 1:
            if high < prev_low:
                prev_value = prev_low - 0.75 * (prev_low - high)
            elif low > prev_high:
                prev_value = prev_high + 0.75 * (low - prev_high)
            else:
                prev_value = prev_open

            prev_sumhaOpen2, prev_sumhaHigh2, prev_sumhaLow2, prev_sumhaClose2 = prev_value*3, prev_value*3, prev_value*3, prev_value*3
            prev_vxmahaOpen2, prev_vxmahaHigh2, prev_vxmahaLow2, prev_vxmahaClose2 = prev_value, prev_value, prev_value, prev_value

        signalOpen4 = (prev_sumhaOpen2 - prev_vxmahaOpen2 + haOpen)/3
        signalLow4 = (prev_sumhaLow2 - prev_vxmahaLow2 + haLow)/3
        signalClose4 = (prev_sumhaClose2 - prev_vxmahaClose2 + haClose)/3

        sumhaOpen2 = prev_sumhaOpen2 - prev_vxmahaOpen2 + haOpen
        sumhaHigh2 = prev_sumhaHigh2 - prev_vxmahaHigh2 + haHigh
        sumhaLow2 = prev_sumhaLow2 - prev_vxmahaLow2 + haLow
        sumhaClose2 = prev_sumhaClose2 - prev_vxmahaClose2 + haClose
        
        vxmahaOpen2 = (sumhaOpen2 - prev_vxmahaOpen2 + haOpen)/3
        vxmahaHigh2 = (sumhaHigh2 - prev_vxmahaHigh2 + haHigh)/3
        vxmahaLow2 = (sumhaLow2 - prev_vxmahaLow2 + haLow)/3
        vxmahaClose2 = (sumhaClose2 - prev_vxmahaClose2 + haClose)/3
        
        signalOpen1 = (haOpen + prevhaOpen)/2
        signalClose1 = (haClose + prevhaClose)/2
        signalLow1 = (haLow + prevhaLow)/2            

        signalOpen2 = (haOpen + prevhaOpen + prev_prevhaOpen)/3
        signalClose2 = (haClose + prevhaClose + prev_prevhaClose)/3
        signalLow2 = (haLow + prevhaLow + prev_prevhaLow)/3
        
        trendTD1 = 1 if signalClose1 > signalOpen1 else -1
        trendTD2 = 1 if signalClose2 > signalOpen2 else -1
        trendTD3 = 1 if signalClose3 > signalOpen3 else -1
        trendTD4 = 1 if signalClose4 > signalOpen4 else -1

        trendTD1 = get_trend(signalClose1, signalOpen1, prev_row[offset + 130], TD1Change, TDClose1, close, prev_row[offset+2], prev_row[offset+3])
        trendTD2 = get_trend(signalClose2, signalOpen2, prev_row[offset + 131], TD2Change, TDClose2, close, prev_row[offset+2], prev_row[offset+3])
        trendTD3 = get_trend(signalClose3, signalOpen3, prev_row[offset + 132], TD3Change, TDClose3, close, prev_row[offset+2], prev_row[offset+3])
        trendTD4 = get_trend(signalClose4, signalOpen4, prev_row[offset + 133], TD4Change, TDClose4, close, prev_row[offset+2], prev_row[offset+3])

        if trendTD1 != prev_row[offset + 130] and group == 1:
            TD1Change = 1
            TDClose1 = close
        if trendTD1 != prev_row[offset + 131] and group == 1:
            TD2Change = 1
            TDClose2 = close
        if trendTD1 != prev_row[offset + 132] and group == 1:
            TD3Change = 1
            TDClose3 = close
        if trendTD1 != prev_row[offset + 133] and group == 1:
            TD4Change = 1
            TDClose4 = close

        values = np.array([
            haOpen, haClose, haLow,
            prevhaOpen, prevhaClose, prevhaLow,
            prev_prevhaOpen, prev_prevhaClose, prev_prevhaLow, 
            sumOpen, sumHigh, sumLow, sumClose, 
            vxmaOpen, vxmaHigh, vxmaLow, vxmaClose, 
            prev_sumOpen, prev_sumHigh, prev_sumLow, prev_sumClose, 
            prev_vxmaOpen, prev_vxmaHigh, prev_vxmaLow, prev_vxmaClose, 
            sumhaOpen1, sumhaHigh1, sumhaLow1, sumhaClose1, 
            vxmahaOpen1, vxmahaHigh1, vxmahaLow1, vxmahaClose1, 
            prev_sumhaOpen1, prev_sumhaHigh1, prev_sumhaLow1, prev_sumhaClose1, 
            prev_vxmahaOpen1, prev_vxmahaHigh1, prev_vxmahaLow1, prev_vxmahaClose1,
            sumhaOpen2, sumhaHigh2, sumhaLow2, sumhaClose2, 
            vxmahaOpen2, vxmahaHigh2, vxmahaLow2, vxmahaClose2, 
            prev_sumhaOpen2, prev_sumhaHigh2, prev_sumhaLow2, prev_sumhaClose2, 
            prev_vxmahaOpen2, prev_vxmahaHigh2, prev_vxmahaLow2, prev_vxmahaClose2,
            signalOpen1, signalClose1, signalLow1,
            signalOpen2, signalClose2, signalLow2,
            signalOpen3, signalClose3, signalLow3,
            signalOpen4, signalClose4, signalLow4,
            trendTD1, trendTD2, trendTD3, trendTD4,
            TD1Change, TD2Change, TD3Change, TD4Change,
            TDClose1, TDClose2, TDClose3, TDClose4
        ], dtype=np.float64)

        values = np.round(values, 2)
        new_row[offset + 61:offset + 142] = values

    return new_row

@njit
def calculate_live_rsi_numba(new_row, prev_row, oversolds, overboughts, element, len_intervals, groups):
    def safe_get(value):
        if np.isnan(value):
            return 0.0
        return value

    for i in range(len_intervals):
        offset = i * element
        group = groups[i]

        session = new_row[offset+9]

        rsi_length = 13
        rsi_ma_length = 8
        k = 2.0 / (rsi_ma_length + 1)
        inverse_length = 1.0 / rsi_ma_length

        open_price, high, low, close = new_row[offset+1], new_row[offset+2], new_row[offset+3], new_row[offset+4]
        price = (open_price + high + low + close) / 4

        prev_close = safe_get(prev_row[offset+13] if group == 1 else prev_row[offset+4])
        prev_rsi_ema = prev_row[offset + 142] if group == 1 else prev_row[offset + 143]
        prev_prev_rsi = safe_get(prev_row[offset + 150] if group == 1 else prev_row[offset+151])
        prev_rsi = safe_get(prev_row[offset + 151] if group == 1 else prev_row[offset+152])
        prev_rsgain = prev_row[offset + 145] if group == 1 else prev_row[offset + 146]
        prev_rsloss = prev_row[offset + 147] if group == 1 else prev_row[offset + 148]

        if session == 1 or np.isnan(prev_rsi_ema):
            rsi_ema = price
            rsgain = (price - prev_close) / max(2, rsi_length)
            rsloss = abs(price - prev_close)
        else:
            rsi_ema = k * price + (1 - k) * prev_rsi_ema

        rsi_ema_diff = rsi_ema - prev_rsi_ema

        if session != 1:
            rsgain = prev_rsgain + inverse_length * (rsi_ema_diff - prev_rsgain)
            rsloss = prev_rsloss + inverse_length * (abs(rsi_ema_diff) - prev_rsloss)

        if rsloss != 0:
            rsgainloss = rsgain / rsloss
        else:
            rsgainloss = 0.0

        rsi = 50 * (rsgainloss + 1)

        rsi_ma = (rsi + prev_rsi + prev_prev_rsi) / 3.0

        trendrsi0 = 0
        trendrsi1 = 0
        trendrsi2 = 0

        if rsi < oversolds[0] and rsi > rsi_ma:
            trendrsi0 = 1
        elif rsi > overboughts[0] and rsi < rsi_ma:
            trendrsi0 = -1

        if rsi < oversolds[1] and rsi > rsi_ma:
            trendrsi1 = 1
        elif rsi > overboughts[1] and rsi < rsi_ma:
            trendrsi1 = -1

        if rsi < oversolds[2] and rsi > rsi_ma:
            trendrsi2 = 1
        elif rsi > overboughts[2] and rsi < rsi_ma:
            trendrsi2 = -1

        values = np.array([prev_rsi_ema, rsi_ema, rsi_ema_diff, prev_rsgain, rsgain, prev_rsloss, rsloss, rsgainloss,
                            prev_prev_rsi, prev_rsi, rsi, rsi_ma, trendrsi0, trendrsi1, trendrsi2], dtype=np.float64)
        values = np.round(values, 2)
        new_row[offset + 142:offset + 157] = values

    return new_row

@njit
def calculate_live_gma_numba(new_row, prev_row, gma_periods, element, len_intervals, groups):
    for i in range(len_intervals):
        offset = i * element
        group = groups[i]

        session = new_row[offset+9]
        close = new_row[offset+4]

        Pi = np.pi
        sqrtOf2 = np.sqrt(2)
        poles = 2

        gmas = np.zeros(6)
        trendgmas = np.zeros(3)
        prev_gmas = np.zeros(6)
        prev_prev_gmas = np.zeros(6)

        counter = 0

        for m in range(3):
            for n in range(2):
                period = max(2, gma_periods[m][n])
                w = 2 * Pi / period
                b = (1 - np.cos(w)) / ((sqrtOf2 ** (2.0 / poles)) - 1.0)
                aa = -b + np.sqrt(b * b + 2 * b)
                a_1 = 1.0 - aa
                a_12 = a_1 ** 2
                a_13 = a_1 ** 3
                a_14 = a_12 ** 2
                a2 = aa ** 2
                a3 = aa ** 3
                a4 = a2 ** 2

                prev_gmas[counter] = prev_row[offset+157+counter] if group == 1 else prev_row[offset+157+12+counter]
                if session == 1:
                    prev_prev_gmas[counter] = prev_row[offset+157+counter] if group == 1 else prev_row[offset+157+12+counter]
                else:
                    prev_prev_gmas[counter] = prev_row[offset+157+6+counter] if group == 1 else prev_row[offset+157+counter]

                y = a2 * close + 2 * a_1 * prev_gmas[counter] - a_12 * prev_prev_gmas[counter]

                if new_row[0] != 0:
                    gmas[counter] = y
                else:
                    gmas[counter] = close

                if counter % 2 != 0:
                    trendgmas[counter//2] = 1 if gmas[counter-1] > gmas[counter] else -1

                counter += 1

        values = np.array([prev_gmas[0], prev_gmas[1], prev_gmas[2], prev_gmas[3], prev_gmas[4], prev_gmas[5],
                           prev_prev_gmas[0], prev_prev_gmas[1], prev_prev_gmas[2], prev_prev_gmas[3], prev_prev_gmas[4], prev_prev_gmas[5],
                           gmas[0], gmas[1], gmas[2], gmas[3], gmas[4], gmas[5],
                           trendgmas[0], trendgmas[1], trendgmas[2]])
        values = np.round(values, 2)
        new_row[offset + 157:offset + 178] = values

    return new_row
        

