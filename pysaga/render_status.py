"""How a render child of the game's client ends: each exit status and what it means.

Written from the client by tools/public/render_status.py, never by hand: the build holds the two equal.
"""

#: {status: what it means}
STATUSES = {
    0: 'the parent closed the stream, or its film ended',
    2: 'the child was not started as a render',
    3: 'the handshake or the environment was refused',
    4: 'a frame was refused',
    5: 'an exception nothing caught ended it',
    6: 'a film was refused',
}
