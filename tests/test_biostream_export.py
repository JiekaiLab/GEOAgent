"""Check the CSV and command produced by the web app, without network requests."""
import csv
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from components import ui_widgets as ui


class BioStreamExportTests(unittest.TestCase):
    def test_routes_and_downloaded_metadata(self):
        # (web label, expected workflow, library_type in the workflow's CSV)
        cases = [
            ('RNA-seq', 'RNA', 'RNA'), ('ATAC-seq', 'ATAC', 'ATAC'),
            ('ChIP-seq', 'ChIP', 'ChIP'), ('ChIP-seq', 'ChIP', 'ChIP'),
            ('scRNA-seq(10x)', 'scRNA', 'GEX'), ('snRNA-seq(10x)', 'scRNA', 'GEX'),
            ('scATAC-seq(10x)', 'scATAC', 'ATAC'),
            ('scRNA-seq(10x scMultiome)', 'scMultiome', 'GEX'),
            ('scATAC-seq(10x scMultiome)', 'scMultiome', 'ATAC'),
            ('RRBS', None, None), ('scTCR-seq(10x)', None, None),
        ]
        gsms = [f'GSM{i}' for i in range(1,len(cases)+1)]
        labels = [row[0] for row in cases]
        frame = pd.DataFrame(dict(gsm_id=gsms, title=gsms, AI_Omics=labels, organism='Mus musculus'))
        names = {gsm: f'sample_{i}' for i,gsm in enumerate(gsms)}
        names['GSM8'] = names['GSM9'] = 'paired_sample'
        chip = [dict(gsm_id='GSM3',antibody='target',control_id='GSM4'),
                dict(gsm_id='GSM4',antibody='Input',control_id=None)]

        def sra(gsm):
            return pd.DataFrame([dict(GSM_ID=gsm,SRR_ID='SRR'+gsm[3:],md5='abc',url='https://example.invalid/sra')])

        with patch.object(ui,'st') as st, patch.object(ui,'generate_sample_names',return_value={'gsm_map':names}) as naming, \
                patch.object(ui,'analyze_chipseq_design',return_value=chip) as chip_pairing, \
                patch('modules.fetch_gsm_info.get_gsm_info',side_effect=sra):
            st.session_state.selected_gse='GSE1'
            st.columns.return_value=[MagicMock(), MagicMock()]
            descriptions={'GSM8':'Library pair A','GSM9':'Library pair A'}
            result=ui.run_download_logic(frame,labels,gsms,'fixture','','fixture',sample_descriptions=descriptions)
            named=naming.call_args.args[0].set_index('gsm_id')['description']
            self.assertEqual(named[named!=''].to_dict(),descriptions)
            self.assertNotIn('description',chip_pairing.call_args.args[0])
            self.assertNotIn('description',result)
            self.assertEqual(len(result),len(gsms))
            self.assertEqual(result.loc[result.GSM_ID=='GSM8','Library_type'].item(),'RNA')
            self.assertEqual(result.loc[result.GSM_ID=='GSM3','Control_ID'].item(),'GSM4')
            ui.show_pipeline_command_area(result,labels)
            downloads={c.kwargs['file_name']:list(csv.DictReader(io.StringIO(c.kwargs['data'])))
                       for c in st.download_button.call_args_list}
            commands=[c.args[0] for c in st.code.call_args_list]
        self.assertEqual(len(downloads),6)
        self.assertEqual(len(commands),6)
        for i,(gsm,(_,workflow,lib)) in enumerate(zip(gsms,cases),1):
            if workflow is None:
                self.assertFalse(any(r['GSM_ID']==gsm for rows in downloads.values() for r in rows))
                continue
            filename=f'metadata_mm10_{workflow}.csv'
            row, = [r for r in downloads[filename] if r['GSM_ID']==gsm]
            self.assertTrue(any(f'bioStream/workflows/{workflow} ' in cmd and filename in cmd for cmd in commands))
            self.assertEqual((row['Sample_ID'],row['Type'],row['Library_type'],row['SRR']),
                             (names[gsm],workflow,lib,f'SRR{i}'))
            if gsm=='GSM3':
                self.assertEqual((row['Antibody'],row['Control_ID']),('target',names['GSM4']))
