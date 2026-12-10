"""Command execution router. It only delegates to 079's existing bounded command engine."""
import re
class ExecutionProcessor:
    PRIORITY=3
    def __init__(self,store,command_handler=None): self.store=store; self.command_handler=command_handler
    def pick(self,text):
        return self.store.pick(re.findall(r"[\w'-]+",str(text).lower()),topic="code_execution",max_nodes=24,max_depth=2)
    def execute(self,command):
        self.pick(command)
        if self.command_handler is None: return "No command handler is attached."
        return self.command_handler(command)
