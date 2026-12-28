"""Make local Gradio examples from test recordings, including a failure case."""
from scripts.order_data import OUT, ROOT, p, np, tempfile, Path


def build():
    folder = OUT/"examples"
    folder.mkdir(exist_ok=True)
    for bearing in ("K005","KI08","KA30"):
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            src = p.extract_archive(ROOT/"archives"/f"{bearing}.rar", Path(tmp), bearing)
            for i in range(1,6):
                record = p.load_record(src/f"N09_M07_F10_{bearing}_{i}.mat")
                t = record["time_axis"]
                x = np.interp(t[0]+np.arange(224000)/64000,t,record["signals"][0])
                path = folder/f"{bearing}_{i}.csv"
                with path.open("w") as f:
                    f.write(f'rpm={record["speed_mean_rpm"]}\nvibration\n')
                    np.savetxt(f,x,fmt="%.12g")


if __name__=="__main__":
    build()
