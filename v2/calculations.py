"""Bounded arithmetic/logic subsystem with a synapse picker."""
import ast, re
class CalculationProcessor:
    PRIORITY=3
    def __init__(self,store): self.store=store
    def pick(self,text):
        return self.store.pick(re.findall(r"[\w'-]+",str(text).lower()),topic="arithmetic",max_nodes=24,max_depth=2)
    def calculate(self,expression,sentence_no=None):
        self.last_picker=self.pick(expression)
        try:
            tree=ast.parse(str(expression),mode="eval")
            allowed=(ast.Expression,ast.Constant,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,
                     ast.FloorDiv,ast.Mod,ast.Pow,ast.UAdd,ast.USub,ast.Load)
            if any(not isinstance(n,allowed) for n in ast.walk(tree)): raise ValueError("unsupported operation")
            if any(isinstance(n,ast.Constant) and (not isinstance(n.value,(int,float)) or isinstance(n.value,bool)) for n in ast.walk(tree)): raise ValueError("numbers only")
            if any(isinstance(n,ast.Pow) and isinstance(getattr(n,"right",None),ast.Constant) and abs(n.right.value)>100 for n in ast.walk(tree)): raise ValueError("exponent limit exceeded")
            value=eval(compile(tree,"<079-calculation>","eval"),{"__builtins__":{}},{})
            if isinstance(value,(int,float)) and abs(value)>10**100: raise ValueError("result limit exceeded")
            return {"ok":True,"value":value}
        except Exception as exc: return {"ok":False,"error":str(exc)}
