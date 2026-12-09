"""Create nc/HyLa_repro.py from the authors' nc/HyLa.py with minimal, checked edits:
 - keep an in-memory copy of the best-validation model (same rule as the authors' -checkpoint:
   saved when val_acc > best so far), so one run yields both final-epoch and early-stopping test acc
 - optional -init_scale (rescales the default U(-1e-4,1e-4) init without touching the RNG stream)
 - print one machine-readable RESULT line, including the software versions, platform and peak memory of the run
Training, data loading, seeding and evaluation code are otherwise unchanged."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()

def rep(old, new):
    global s
    assert s.count(old) == 1, f"expected exactly one match for: {old[:80]!r}"
    s = s.replace(old, new)

rep("import gc\n", "import gc\nimport copy\nimport platform\nimport resource\n")
rep("""    val_acc_best = 0.0
    train_acc_best = 0.0
""", """    val_acc_best = 0.0
    train_acc_best = 0.0
    best_state = None  # repro: in-memory copy of the best-validation model
""")
rep("""        if val_acc>val_acc_best:
            val_acc_best = val_acc
""", """        if val_acc>val_acc_best:
            val_acc_best = val_acc
            best_state = {'epoch': epoch,
                          'f': copy.deepcopy(model_f.state_dict()),
                          'c': copy.deepcopy(model_c.state_dict())}
""")
rep("    return train_acc, train_acc_best, val_acc, val_acc_best\n",
    "    return train_acc, train_acc_best, val_acc, val_acc_best, best_state\n")
rep("""    parser.add_argument('-tuned', action='store_true', default=False, help='whether use tuned hyper-parameters')
""", """    parser.add_argument('-tuned', action='store_true', default=False, help='whether use tuned hyper-parameters')
    parser.add_argument('-tag', type=str, default='', help='repro: label of this configuration')
    parser.add_argument('-init_scale', type=float, default=None,
                        help='repro: rescale the default U(-1e-4,1e-4) embedding init to U(-a,a)')
""")
rep("""    opt = parser.parse_args()
""", """    opt = parser.parse_args()
    t_process_start = timeit.default_timer()
""")
rep("""    model_f = build_model(opt, feature_dim).to(opt.device)
""", """    model_f = build_model(opt, feature_dim).to(opt.device)
    if opt.init_scale is not None:
        with torch.no_grad():
            model_f.lt.weight.mul_(opt.init_scale / 1e-4)
""")
rep("""    train_acc, train_acc_best, val_acc, val_acc_best = train(
        model_f, model_c, optimizer_f, optimizer_c, 
        data, opt, log, progress=opt.progress, ckps=ckps)
""", """    train_acc, train_acc_best, val_acc, val_acc_best, best_state = train(
        model_f, model_c, optimizer_f, optimizer_c, 
        data, opt, log, progress=opt.progress, ckps=ckps)
    t_train = timeit.default_timer() - t_start_all
""")
s = s.rstrip()
tail = "if __name__ == '__main__':\n    main()"
assert s.endswith(tail)
s = s[: -len(tail)] + """    # repro: early-stopping estimate = test accuracy of the best-validation model
    test_acc_es, es_epoch = float('nan'), -1
    if best_state is not None:
        model_f.load_state_dict(best_state['f'])
        model_c.load_state_dict(best_state['c'])
        test_acc_es = test_regression(
            model_f, model_c, data['features'][data['idx_test']], data['labels'][data['idx_test']].to(opt.device),
            metric = opt.metric)
        es_epoch = best_state['epoch']
    import scipy, networkx
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    peak_rss_mb = peak / 2**20 if sys.platform == 'darwin' else peak / 2**10
    print('RESULT ' + json.dumps({
        'dataset': opt.dataset, 'tag': opt.tag, 'seed': opt.seed, 'tuned': opt.tuned,
        'use_feats': opt.use_feats, 'he_dim': opt.he_dim, 'hyla_dim': opt.hyla_dim, 'order': opt.order,
        'lambda_scale': opt.lambda_scale, 'lr_e': opt.lr_e, 'lr_c': opt.lr_c, 'epochs': opt.epochs,
        'init_scale': opt.init_scale if opt.init_scale is not None else 1e-4, 'metric': opt.metric,
        'test_final': float(test_acc), 'test_es': float(test_acc_es), 'es_epoch': es_epoch,
        'val_final': float(val_acc), 'val_best': float(val_acc_best), 'train_final': float(train_acc),
        'train_time_s': round(t_train, 2), 'total_time_s': round(timeit.default_timer() - t_process_start, 2),
        'torch': torch.__version__, 'python': platform.python_version(), 'numpy': np.__version__,
        'scipy': scipy.__version__, 'networkx': networkx.__version__, 'system': platform.system(),
        'machine': platform.machine(), 'peak_rss_mb': round(peak_rss_mb, 1)}), flush=True)

if __name__ == '__main__':
    main()
"""
open(dst, "w").write(s)
print("wrote", dst)
