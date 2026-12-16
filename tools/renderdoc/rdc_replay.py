# SPDX-FileCopyrightText: Copyright 2026 Vibeden contributors
# SPDX-FileCopyrightText: Copyright 2026 VibeRden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs inside qrenderdoc (qrenderdoc.exe --python rdc_replay.py), started by rdc.py; not meant to be run by hand.

qrenderdoc gives the script neither arguments nor __file__: the job comes in the JSON file named by VIBERDEN_RDC_JOB, and
the result goes to the file the job names ("result"). The process always exits after writing it (os._exit), so
qrenderdoc never opens its window. RenderDoc 1.47 bundles Python 3.8.

Job: {"command": ..., "result": path, ...}; the commands and their fields are rdc.py's (see its docstring). The result
is {"log": [...], "error": traceback or null, ...}: an exception is written as "error", never swallowed.
"""
import json
import os
import time
import traceback

import renderdoc as rd

ACTION_KINDS = ('Drawcall', 'Dispatch', 'Clear', 'Copy', 'Resolve', 'Present')
HISTORY_FLAGS = ('sampleMasked', 'backfaceCulled', 'depthClipped', 'depthBoundsFailed', 'viewClipped', 'scissorClipped',
                 'shaderDiscarded', 'depthTestFailed', 'stencilTestFailed', 'unboundPS', 'directShaderWrite')


def succeeded(status):
    # OpenFile and OpenCapture return a ResultDetails (OK()) since RenderDoc 1.28, a bare code before.
    return status.OK() if hasattr(status, 'OK') else status == rd.ResultCode.Succeeded


def resource_name(rid):
    return str(rid)


def flatten(actions, acc):
    for action in actions:
        acc.append(action)
        flatten(action.children, acc)
    return acc


def texture_row(tex):
    return [tex.width, tex.height, tex.depth, tex.arraysize, tex.mips, str(tex.format.Name())]


def save_png(ctl, rid, path, keep_alpha=False):
    save = rd.TextureSave()
    save.resourceId = rid
    save.destType = rd.FileType.PNG
    save.alpha = rd.AlphaMapping.Preserve if keep_alpha else rd.AlphaMapping.Discard
    ctl.SaveTexture(save, path)
    return path


class Replay:
    def __init__(self, ctl):
        self.ctl = ctl
        self.textures = {resource_name(t.resourceId): t for t in ctl.GetTextures()}
        self.actions = flatten(ctl.GetRootActions(), [])
        self.by_eid = {a.eventId: a for a in self.actions}

    def texture(self, name):
        if name not in self.textures:
            raise KeyError('no texture %s in the capture' % name)
        return self.textures[name]

    def fragment_reads(self, eid):
        """The fragment stage's read-only resources at eid, its colour targets and viewport 0."""
        self.ctl.SetFrameEvent(eid, True)
        state = self.ctl.GetPipelineState()
        reads = []
        for bound in state.GetReadOnlyResources(rd.ShaderStage.Fragment):
            rid = bound.descriptor.resource
            if rid == rd.ResourceId.Null():
                continue
            tex = self.textures.get(resource_name(rid))
            reads.append({'resource': resource_name(rid), 'texture': texture_row(tex) if tex else None})
        vp = state.GetViewport(0)
        targets = [resource_name(t.resource) for t in state.GetOutputTargets() if t.resource != rd.ResourceId.Null()]
        return {'reads': reads, 'targets': targets, 'viewport': [vp.x, vp.y, vp.width, vp.height]}

    def history(self, name, x, y):
        tex = self.texture(name)
        mods = self.ctl.PixelHistory(tex.resourceId, x, y, rd.Subresource(0, 0, 0), rd.CompType.Typeless)
        return [{'eid': m.eventId, 'passed': m.Passed(), 'primitive': m.primitiveID,
                 'pre': [round(v, 4) for v in m.preMod.col.floatValue],
                 'shader': [round(v, 4) for v in m.shaderOut.col.floatValue],
                 'post': [round(v, 4) for v in m.postMod.col.floatValue],
                 'flags': [n for n in HISTORY_FLAGS if getattr(m, n)]} for m in mods]


def cmd_capture(job, result):
    """Connects to the first running target with the RenderDoc layer and captures job["frames"] frames."""
    ident = rd.EnumerateRemoteTargets('', 0)
    if ident == 0:
        raise RuntimeError('no running program with the RenderDoc layer (launch it with the renderdoc profile)')
    control = rd.CreateTargetControl('', ident, 'viberden-rdc', True)
    if control is None:
        raise RuntimeError('could not connect to target %d (another client may hold it)' % ident)
    result['target'] = {'name': control.GetTarget(), 'pid': control.GetPID()}
    captures = []
    deadline = time.time() + job.get('timeout', 120)
    triggered = None
    try:
        while time.time() < deadline and len(captures) < job.get('frames', 1):
            if not triggered and control.GetAPI():
                triggered = int(time.time())
                control.TriggerCapture(job.get('frames', 1))
                result['log'].append('triggered on %s' % control.GetAPI())
            msg = control.ReceiveMessage(None)
            if msg.type == rd.TargetControlMessageType.NewCapture:
                new = msg.newCapture
                # On connect the target lists the captures it already made: keep only the ones of this trigger.
                if triggered is None or new.timestamp < triggered:
                    result['log'].append('skipped earlier capture %s' % new.path)
                else:
                    captures.append({'path': new.path, 'frame': new.frameNumber})
            elif msg.type == rd.TargetControlMessageType.Disconnected:
                raise RuntimeError('the target disconnected before the capture arrived')
            time.sleep(0.05)
    finally:
        control.Shutdown()
    if not captures:
        raise RuntimeError('no capture within %s s (triggered: %s)' % (job.get('timeout', 120), triggered is not None))
    result['captures'] = captures


def cmd_actions(replay, job, result):
    kinds = [getattr(rd.ActionFlags, k) for k in ACTION_KINDS]
    sfile = replay.ctl.GetStructuredFile()
    rows = []
    last_draw = None
    for action in replay.actions:
        if not any(action.flags & k for k in kinds):
            continue
        rows.append({'eid': action.eventId, 'name': action.GetName(sfile),
                     'kinds': [n for n, k in zip(ACTION_KINDS, kinds) if action.flags & k],
                     'outputs': [resource_name(o) for o in action.outputs if o != rd.ResourceId.Null()],
                     'depth': resource_name(action.depthOut) if action.depthOut != rd.ResourceId.Null() else None})
        if action.flags & rd.ActionFlags.Drawcall:
            last_draw = action
    result['actions'] = rows
    result['textures'] = {name: texture_row(t) for name, t in replay.textures.items()}
    if job.get('save_last') and last_draw is not None:
        replay.ctl.SetFrameEvent(last_draw.eventId, True)
        target = [o for o in last_draw.outputs if o != rd.ResourceId.Null()][0]
        result['last_draw'] = {'eid': last_draw.eventId, 'target': resource_name(target),
                               'png': save_png(replay.ctl, target, job['save_last'])}


def cmd_draw(replay, job, result):
    eid = job['eid']
    if eid not in replay.by_eid:
        raise KeyError('no action with eid %d' % eid)
    info = replay.fragment_reads(eid)
    state = replay.ctl.GetPipelineState()
    info['shaders'] = {'vertex': resource_name(state.GetShader(rd.ShaderStage.Vertex)),
                       'fragment': resource_name(state.GetShader(rd.ShaderStage.Fragment))}
    out_dir = job.get('save_textures')
    if out_dir:
        for row in info['reads'] + [{'resource': t} for t in info['targets']]:
            tex = replay.textures.get(row['resource'])
            if tex is None:
                continue
            row['png'] = save_png(replay.ctl, tex.resourceId,
                                  os.path.join(out_dir, 'eid%d_%s.png' % (eid, row['resource'].split('::')[-1])),
                                  keep_alpha=True)
    disasm_dir = job.get('disasm')
    reflection = state.GetShaderReflection(rd.ShaderStage.Fragment)
    if disasm_dir and reflection is not None:
        targets = replay.ctl.GetDisassemblyTargets(True)
        text = replay.ctl.DisassembleShader(state.GetGraphicsPipelineObject(), reflection, targets[0])
        path = os.path.join(disasm_dir, 'eid%d_fragment.txt' % eid)
        with open(path, 'w') as f:
            f.write(text)
        info['disassembly'] = {'target': targets[0], 'path': path}
    result['draw'] = info


def cmd_history(replay, job, result):
    result['history'] = {'%d,%d' % (x, y): replay.history(job['resource'], x, y) for x, y in job['points']}


def cmd_walk(replay, job, result):
    """Follows each point back through draws that sample one texture, mapping it through the viewport."""
    chains = {}
    for x0, y0 in job['points']:
        name, x, y = job['resource'], x0, y0
        chain = []
        for _ in range(job.get('steps', 12)):
            mods = replay.history(name, x, y)
            if not mods:
                chain.append({'resource': name, 'xy': [x, y], 'stop': 'no modification'})
                break
            passed = [m for m in mods if m['passed']]
            last = passed[-1] if passed else mods[-1]
            info = replay.fragment_reads(last['eid'])
            chain.append({'resource': name, 'xy': [x, y], 'eid': last['eid'], 'value': last['post'],
                          'modifications': len(mods), 'reads': info['reads'], 'viewport': info['viewport']})
            if len(info['reads']) != 1 or info['reads'][0]['texture'] is None:
                chain[-1]['stop'] = 'the draw reads %d resources' % len(info['reads'])
                break
            vp = info['viewport']
            src = replay.texture(info['reads'][0]['resource'])
            x = int((x - vp[0]) / vp[2] * src.width)
            y = int((y - vp[1]) / vp[3] * src.height)
            name = info['reads'][0]['resource']
        chains['%d,%d' % (x0, y0)] = chain
    result['walk'] = chains


def cmd_script(replay, job, result):
    """Runs a user file with ctl, rd, replay, job and result in scope; it stores what it finds in result."""
    with open(job['script']) as f:
        code = f.read()
    exec(compile(code, job['script'], 'exec'),
         {'ctl': replay.ctl, 'rd': rd, 'replay': replay, 'job': job, 'result': result})


REPLAY_COMMANDS = {'actions': cmd_actions, 'draw': cmd_draw, 'history': cmd_history, 'walk': cmd_walk,
                   'script': cmd_script}


def run(job, result):
    if job['command'] == 'capture':
        cmd_capture(job, result)
        return
    command = REPLAY_COMMANDS[job['command']]
    cap = rd.OpenCaptureFile()
    try:
        status = cap.OpenFile(job['capture'], '', None)
        if not succeeded(status):
            raise RuntimeError('cannot open %s: %s' % (job['capture'], status))
        status, ctl = cap.OpenCapture(rd.ReplayOptions(), None)
        if not succeeded(status):
            raise RuntimeError('cannot replay %s: %s' % (job['capture'], status))
        try:
            command(Replay(ctl), job, result)
        finally:
            ctl.Shutdown()
    finally:
        cap.Shutdown()


def main():
    result = {'log': [], 'error': None}
    job = None
    try:
        with open(os.environ['VIBERDEN_RDC_JOB']) as f:
            job = json.load(f)
        if job.get('started'):
            # rdc.py waits for this file to tell a script that runs from a qrenderdoc that never started it.
            with open(job['started'], 'w') as f:
                f.write('started\n')
        run(job, result)
    except Exception:
        result['error'] = traceback.format_exc()
    if job is not None and job.get('result'):
        with open(job['result'], 'w') as f:
            json.dump(result, f, indent=1)
    os._exit(0)


main()
