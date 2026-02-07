import h5py, json
f='Emotion_Detection.h5'
with h5py.File(f,'r') as hf:
    print('Top keys:', list(hf.keys()))
    print('\nAttributes:')
    for k,v in hf.attrs.items():
        t = type(v)
        vl = v if (isinstance(v,(str,bytes)) and len(str(v))<200) else f'<{t}>'
        print(' -', k, ':', vl)
    print('\nChecking model_config in attrs...')
    if 'model_config' in hf.attrs:
        mc = hf.attrs['model_config']
        try:
            if isinstance(mc, (bytes, bytearray)):
                cfg = json.loads(mc.decode('utf-8'))
            else:
                cfg = json.loads(mc)
            print('model_config parsed. Top keys:', list(cfg.keys()))
            # try to find layers
            if 'config' in cfg and isinstance(cfg['config'], dict):
                layers = cfg['config'].get('layers') or cfg['config'].get('layers')
            else:
                layers = cfg.get('layers')
            print('layers count:', len(layers) if layers else 0)
            if layers:
                print('First layer config snippet:', list(layers[0].keys()))
        except Exception as e:
            print('Failed to parse model_config:', e)
    else:
        print('model_config not in attrs')
    print('\nTop-level datasets/groups:')
    for k in hf.keys():
        try:
            obj = hf[k]
            print(' -', k, 'type:', type(obj), 'keys/sample:', list(obj.keys())[:10])
        except Exception as e:
            print(' -', k, 'error reading', e)
    # list model_weights groups if present
    if 'model_weights' in hf:
        print('\nmodel_weights groups (first 30):')
        print(list(hf['model_weights'].keys())[:30])
print('\nDone')
