def step(frame, state):
    return (
        frame[0] + frame[0] + frame[0] + frame[1] > 183,
        (state[1] - state[0] > 12) if frame[3] == 100 else False,
        (1 if frame[0] > 65 else 2) if frame[2] > 40 else 0,
        (frame[1] if frame[0] > 40 else state[0], state[0] if frame[0] > 40 else state[1], 0, 0),
    )
