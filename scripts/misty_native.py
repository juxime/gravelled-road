"""ctypes access to the actual referee; never passed into the Misty process."""
import ctypes as c
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


class Native:
    def __init__(self):
        self.lib=c.CDLL(str(ROOT/'build/misty_bridge.so'))
        types={
            'game_create':([],c.c_void_p),'bridge_free':([c.c_void_p],None),
            'game_set':([c.c_void_p,c.POINTER(c.c_int8),*([c.c_int]*5)],None),
            'game_moves':([c.c_void_p,c.c_int,c.POINTER(c.c_int),c.c_char_p],c.c_int),
            'game_view':([c.c_void_p,c.c_int,c.c_char_p],None),
            'game_step':([c.c_void_p,c.c_int,c.c_int],c.c_int),
            'game_read':([c.c_void_p,c.POINTER(c.c_int8),c.POINTER(c.c_int)],None),
            'game_encode':([c.c_void_p,c.c_int,c.POINTER(c.c_float)],None),
            'game_targets':([c.c_void_p,c.c_int,c.POINTER(c.c_ubyte)],None),
            'cpu_policy_create':([c.c_char_p],c.c_void_p),
            'cpu_policy_reset':([c.c_void_p],None),
            'cpu_policy_action':([c.c_void_p,c.c_void_p,c.c_int],c.c_int),
            'cpu_policy_sample':([c.c_void_p,c.c_void_p,c.c_int,c.POINTER(c.c_uint64)],c.c_int),
            'cpu_policy_destroy':([c.c_void_p],None)}
        for name,(args,result) in types.items():
            f=getattr(self.lib,name);f.argtypes=args;f.restype=result

    def set_board(self,game,board):
        import chess
        cells=(c.c_int8*64)(*(board.piece_type_at(i)*(1 if board.color_at(i) else -1)
            if board.piece_at(i) else 0 for i in range(64)))
        rights=sum((1<<i) for i,square in enumerate((chess.H1,chess.A1,chess.H8,chess.A8))
            if board.castling_rights&(1<<square))
        self.lib.game_set(game,cells,1 if board.turn else -1,rights,
            board.ep_square if board.ep_square is not None else -1,board.halfmove_clock,board.ply())

    def view(self,game,color):
        result=c.create_string_buffer(65);self.lib.game_view(game,color,result);return result.value.decode()

    def moves(self,game,color):
        actions=(c.c_int*256)();ucis=c.create_string_buffer(256*6)
        count=self.lib.game_moves(game,color,actions,ucis)
        return {ucis.raw[i*6:i*6+6].split(b'\0')[0].decode():actions[i] for i in range(count)}

    def metadata(self,game):
        cells=(c.c_int8*64)();meta=(c.c_int*8)();self.lib.game_read(game,cells,meta)
        return list(meta)

    def encode(self,game,color):
        result=(c.c_float*899)();self.lib.game_encode(game,color,result);return list(result)

    def targets(self,game,color):
        result=(c.c_ubyte*64)();self.lib.game_targets(game,color,result)
        return [value if value<7 else -100 for value in result]
