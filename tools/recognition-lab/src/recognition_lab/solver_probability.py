"""Display exact solver risks without rounding interior values to certainty."""


def format_probability(probability, decimals=2):
    if probability is None:
        return 'Unavailable'
    scale = 10 ** decimals
    maximum = 100 * scale
    units = round(probability * maximum)
    prefix = ''
    if units == 0 and probability != 0:
        prefix, units = '<', 1
    elif units == maximum and probability != 1:
        prefix, units = '>', maximum - 1
    whole, remainder = divmod(units, scale)
    fraction = f'.{remainder:0{decimals}d}' if decimals else ''
    return f'{prefix}{whole}{fraction}%'
