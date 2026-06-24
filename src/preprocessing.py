from obspy import read


def load_sample_trace():

    st = read()

    tr = st[0]

    return tr


def detrend_trace(trace):

    trace_copy = trace.copy()

    trace_copy.detrend("linear")

    return trace_copy

def bandpass_filter(trace, freqmin=1, freqmax=20):

    trace_copy = trace.copy()

    trace_copy.filter(
        "bandpass",
        freqmin=freqmin,
        freqmax=freqmax
    )

    return trace_copy