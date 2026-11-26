"""Inference-only early World control through the installed step-end callback."""


class WorldSchedule:
    def __init__(self, world, state, steps=28, enabled_steps=9):
        if type(steps) is not int or type(enabled_steps) is not int or not 0<=enabled_steps<=steps or steps<1:
            raise ValueError('Use integer 0 <= enabled_steps <= actual sampling steps')
        if state is None and enabled_steps:
            raise ValueError('Enabled World requires an input state')
        self.world,self.state,self.steps,self.enabled_steps=world,state,steps,enabled_steps
        self.records=[]

    def __enter__(self):
        self.saved=self.world.current
        self.world.set_world(self.state if self.enabled_steps else None)
        return self

    def __call__(self, pipeline, index, timestep, callback_kwargs):
        if pipeline.num_timesteps!=self.steps or index!=len(self.records):
            raise ValueError('Sampling timestep count/order differs from scheduled protocol')
        expected=index<self.enabled_steps
        if (self.world.current is not None)!=expected:
            raise ValueError('Unexpected World state at step end')
        self.records.append(dict(step=index,world_enabled=expected))
        if index+1==self.enabled_steps:
            self.world.set_world(None)
        return callback_kwargs  # No modifications to latents, prompt or padding.

    def __exit__(self, exc_type, exc, traceback):
        self.world.current=self.saved
        if exc_type is None and len(self.records)!=self.steps:
            raise ValueError('Not all requested denoising steps completed')

